// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"

#ifdef SPACEMIT_HAS_TRITON
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/operator_manager.h"
#include "triton_kernel/triton_launcher.h"
#ifdef SPACEMIT_TRITON_HAS_OPERATOR_PLANS
#include "contrib_ops/whole_operator_workspace.h"
#include "spe_kernel_cxx_v2.h"

#include <cstring>
#include <limits>
#include <new>
#endif
#endif

namespace spacemit::operator_impl {
#ifdef SPACEMIT_TRITON_HAS_OPERATOR_PLANS
namespace {
using triton_kernel::CompactPlan;
using triton_kernel::RowPlan;

bool HasPorts(const DispatchInputs & args, size_t inputs, size_t outputs) {
    if (args.outputs.size() != outputs || args.inputs.size() < inputs) {
        return false;
    }
    for (size_t index = 0; index < args.inputs.size(); ++index) {
        if (args.item.HasInput(index) != (index < inputs)) {
            return false;
        }
    }
    return true;
}

class TritonDispatch : public ComputeDispatch {
  public:
    using Tensors = std::vector<DLTensor *>;

    TritonDispatch(std::string_view name, size_t inputs, const DispatchInputs & args, bool exact_alias = false) :
        name_(name),
        exact_alias_(exact_alias) {
        for (size_t i = 0; i < inputs; ++i) {
            input_layouts_.push_back(detail::Layout(args.inputs[i]));
        }
        for (const auto & output : args.outputs) {
            output_layouts_.push_back(detail::Layout(output));
        }
    }

    std::string_view Name() const final { return name_; }

    void Run(const Tensors &  inputs,
             Tensors &        outputs,
             void *           scratch,
             int64_t          worker,
             int64_t          workers,
             spert::Context * context) const final {
        SPINE_EXPECT(context, "Triton requires a worker context");
        if (!bindings_validated_) {
            for (size_t i = 0; i < output_layouts_.size(); ++i) {
                const auto & output = output_layouts_[i];
                output.ValidateBase(outputs[i]->data);
                for (size_t j = 0; j < input_layouts_.size(); ++j) {
                    const auto & input = input_layouts_[j];
                    if (exact_alias_) {
                        detail::ValidateElementwiseAlias(inputs[j]->data, input, outputs[i]->data, output,
                                                         outputs[i]->dtype);
                    } else {
                        input.ValidateBase(inputs[j]->data);
                        SPINE_EXPECT(!LayoutsOverlap(inputs[j]->data, input.span, outputs[i]->data, output.span),
                                     "Triton input/output storage overlaps");
                    }
                }
                for (size_t j = 0; j < i; ++j) {
                    SPINE_EXPECT(
                        !LayoutsOverlap(outputs[j]->data, output_layouts_[j].span, outputs[i]->data, output.span),
                        "Triton outputs overlap");
                }
            }
        }
        Execute(inputs, outputs, scratch, worker, workers, *context);
    }

  private:
    virtual void Execute(const Tensors &, const Tensors &, void *, int64_t, int64_t, spert::Context &) const = 0;

    std::vector<TensorLayout> input_layouts_, output_layouts_;
    std::string_view          name_;
    bool                      exact_alias_;
};

template <size_t N, typename Plan> class TileDispatch final : public TritonDispatch {
  public:
    TileDispatch(const DispatchInputs & args, Plan plan, bool exact_alias = false) :
        TritonDispatch(plan.Name(), N - 1, args, exact_alias),
        plan_(std::move(plan)) {}

  private:
    void Execute(const Tensors & inputs,
                 const Tensors & outputs,
                 void *,
                 int64_t          worker,
                 int64_t          workers,
                 spert::Context & context) const override {
        typename Plan::Ports ports{};
        std::copy_n(inputs.begin(), N - 1, ports.begin());
        ports.back() = outputs[0];
        plan_.Run(ports, &context, worker, workers);
    }

    Plan plan_;
};

template <size_t N>
std::unique_ptr<ComputeDispatch> BindPointwise(const DispatchInputs & args, std::string_view entry, bool exact_alias) {
    if (!HasPorts(args, N - 1, 1)) {
        return {};
    }
    const auto & output = args.outputs[0];
    if (!output.element_strides.empty()) {
        return {};
    }
    for (size_t index = 0; index < N - 1; ++index) {
        const auto & input = args.inputs[index];
        if (input.shape != output.shape || input.dtype != output.dtype || !input.element_strides.empty()) {
            return {};
        }
    }
    CompactPlan<N> plan;
    plan.Bind(args.item.OpType(), output.dtype, output.ElementCount(), args.options.shared_mem_bytes, entry);
    if (!plan) {
        return {};
    }
    return std::make_unique<TileDispatch<N, CompactPlan<N>>>(args, plan, exact_alias);
}

template <size_t N>
std::unique_ptr<ComputeDispatch> BindGroupedRows(const DispatchInputs & args,
                                                 std::string_view       entry,
                                                 const char *           groups_attr,
                                                 const char *           equal_groups_attr) {
    if (!HasPorts(args, N - 1, 1)) {
        return {};
    }
    const auto groups = args.item.GetIntAttribute(groups_attr);
    if (groups <= 0 || groups != args.item.GetIntAttribute(equal_groups_attr, groups)) {
        return {};
    }
    typename RowPlan<N>::Ports ports{};
    std::copy_n(args.item.GetInputs().begin(), N - 1, ports.begin());
    ports.back() = &args.item.GetOutput(0);
    RowPlan<N> plan;
    plan.Bind(args.item.OpType(), ports, groups, args.options.shared_mem_bytes, args.options.workers, entry);
    if (!plan) {
        return {};
    }
    return std::make_unique<TileDispatch<N, RowPlan<N>>>(args, plan);
}

#ifdef SPACEMIT_TRITON_HAS_STAGES
class LastAxisDispatch final : public TritonDispatch {
  public:
    LastAxisDispatch(const DispatchInputs &     args,
                     std::string_view           entry,
                     triton_kernel::Stage<2, 0> stage,
                     int64_t                    width) :
        TritonDispatch(entry, 1, args),
        stage_(stage),
        width_(width),
        rows_(args.outputs[0].ElementCount()),
        bytes_(core::DTypeBytes(args.outputs[0].dtype)) {}

  private:
    void Execute(const Tensors & inputs,
                 const Tensors & outputs,
                 void *,
                 int64_t          worker,
                 int64_t          workers,
                 spert::Context & context) const override {
        auto *     input  = static_cast<char *>(inputs[0]->data);
        auto *     output = static_cast<char *>(outputs[0]->data);
        const auto begin  = detail::PartitionStart(rows_, worker, workers);
        const auto end    = detail::PartitionStart(rows_, worker + 1, workers);
        for (auto row = begin; row < end; ++row) {
            stage_.Run(
                context,
                { stage_.Buffer(input + row * width_ * bytes_, width_), stage_.Buffer(output + row * bytes_, 1) }, {});
        }
    }

    triton_kernel::Stage<2, 0> stage_;
    int64_t                    width_, rows_, bytes_;
};

std::unique_ptr<ComputeDispatch> BindLastAxis(const DispatchInputs & args,
                                              std::string_view       entry,
                                              std::string_view       stage_name,
                                              int                    bits,
                                              int64_t                width,
                                              const char *           axis_name,
                                              const char *           keepdim_name) {
    if (!HasPorts(args, 1, 1)) {
        return {};
    }
    const auto & input  = args.inputs[0];
    const auto & output = args.outputs[0];
    const auto   dtype  = bits == 16 ? core::dtype::kFloat16 : core::dtype::kFloat32;
    if (input.dtype != dtype || output.dtype != dtype || !input.element_strides.empty() ||
        !output.element_strides.empty() || input.shape.empty() || input.shape.back() != width ||
        !output.ElementCount()) {
        return {};
    }
    const auto axis = args.item.GetIntsAttribute(axis_name);
    if (axis.size() != 1 || (axis[0] != -1 && axis[0] != int64_t(input.shape.size() - 1))) {
        return {};
    }
    auto expected = input.shape;
    expected.pop_back();
    if (args.item.GetBoolAttribute(keepdim_name, false)) {
        expected.push_back(1);
    }
    triton_kernel::Stage<2, 0> stage(stage_name, bits == 16 ? "fp16,fp16" : "fp32,fp32");
    if (output.shape != expected || !stage) {
        return {};
    }
    return std::make_unique<LastAxisDispatch>(args, entry, stage, width);
}

template <size_t Ports, size_t Scalars> class WholeDispatch final : public TritonDispatch {
  public:
    using Stage = triton_kernel::Stage<Ports, Scalars>;

    WholeDispatch(const DispatchInputs &       args,
                  std::string_view             entry,
                  Stage                        stage,
                  size_t                       inputs,
                  std::array<int64_t, Ports>   spans,
                  std::array<int32_t, Scalars> scalars) :
        TritonDispatch(entry, inputs, args),
        stage_(stage),
        input_count_(inputs),
        spans_(spans),
        scalars_(scalars) {}

  private:
    void Execute(const Tensors & inputs,
                 const Tensors & outputs,
                 void *,
                 int64_t worker,
                 int64_t,
                 spert::Context & context) const override {
        if (worker != 0) {
            return;
        }
        std::array<triton_kernel::MemRef, Ports> buffers;
        for (size_t i = 0; i < Ports; ++i) {
            const auto * tensor = i < input_count_ ? inputs[i] : outputs[i - input_count_];
            buffers[i]          = stage_.Buffer(tensor->data, spans_[i]);
        }
        stage_.Run(context, buffers, scalars_);
    }

    Stage                        stage_;
    size_t                       input_count_;
    std::array<int64_t, Ports>   spans_;
    std::array<int32_t, Scalars> scalars_;
};

template <size_t Ports, size_t Scalars>
std::unique_ptr<ComputeDispatch> BindWhole(const DispatchInputs &                          args,
                                           std::string_view                                entry,
                                           std::string_view                                stage_name,
                                           std::string_view                                dtypes,
                                           size_t                                          inputs,
                                           const std::array<std::array<int, 2>, Scalars> & bindings) {
    if (!HasPorts(args, inputs, Ports - inputs)) {
        return {};
    }
    const auto spec = [&](size_t i) -> const SpineTensorInfo & {
        return i < inputs ? args.inputs[i] : args.outputs[i - inputs];
    };
    auto                       remaining = dtypes;
    std::array<int64_t, Ports> spans{};
    for (size_t i = 0; i < Ports; ++i) {
        const auto   type   = remaining.substr(0, 4);
        const auto   dtype  = type == "fp16" ? core::dtype::kFloat16 : core::dtype::kFloat32;
        const auto & tensor = spec(i);
        spans[i]            = tensor.ElementCount();
        if (tensor.dtype != dtype || !tensor.element_strides.empty() || spans[i] <= 0 || spans[i] > INT32_MAX) {
            return {};
        }
        remaining.remove_prefix(i + 1 == Ports ? 4 : 5);
    }
    std::array<int32_t, Scalars> scalars{};
    for (size_t i = 0; i < Scalars; ++i) {
        const auto [port, dimension] = bindings[i];
        const auto & shape           = spec(port).shape;
        if (dimension >= static_cast<int64_t>(shape.size())) {
            return {};
        }
        scalars[i] = static_cast<int32_t>(dimension < 0 ? spans[port] : shape[dimension]);
    }
    triton_kernel::Stage<Ports, Scalars> stage(stage_name, dtypes);
    if (!stage) {
        return {};
    }
    return std::make_unique<WholeDispatch<Ports, Scalars>>(args, entry, stage, inputs, spans, scalars);
}
#endif

namespace workspace = mlir::speir::speoperator::workspace_detail;
namespace sk        = mlir::speir::spekernel;
using triton_kernel::MemRef;

inline int64_t ScheduleAdd(int64_t a, int64_t b) {
    int64_t result;
    SPINE_EXPECT(!__builtin_add_overflow(a, b, &result), "Triton schedule addition overflow");
    return result;
}

inline int64_t ScheduleSub(int64_t a, int64_t b) {
    int64_t result;
    SPINE_EXPECT(!__builtin_sub_overflow(a, b, &result), "Triton schedule subtraction overflow");
    return result;
}

inline int64_t ScheduleMultiply(int64_t a, int64_t b) {
    int64_t result;
    SPINE_EXPECT(!__builtin_mul_overflow(a, b, &result), "Triton schedule multiplication overflow");
    return result;
}

inline int64_t ScheduleCeilDivide(int64_t a, int64_t b) {
    SPINE_EXPECT(a >= 0 && b > 0, "Invalid Triton schedule ceildiv");
    return detail::CeilDivide(a, b);
}

inline int32_t ScheduleScalar(int64_t value) {
    SPINE_EXPECT(value >= INT32_MIN && value <= INT32_MAX, "Triton scalar exceeds i32");
    return static_cast<int32_t>(value);
}

inline MemRef Buffer(void * address, int64_t size) {
    return { address, address, 0, size, 1 };
}

template <typename T, size_t N> MemRef Buffer(T (&buf)[N]) {
    return Buffer(buf, N);
}

template <typename T, size_t N> MemRef Slice(T (&buf)[N], int64_t begin, int64_t size) {
    SPINE_EXPECT(begin >= 0 && size >= 0 && begin <= static_cast<int64_t>(N) && size <= static_cast<int64_t>(N) - begin,
                 "Triton scratch slice is out of bounds");
    return Buffer(buf + begin, size);
}

template <typename T> void Copy(MemRef dest, MemRef src) {
    SPINE_EXPECT(dest.size == src.size, "Triton copy spans must match");
    std::memmove(dest.data, src.data, dest.size * sizeof(T));
}

template <typename T> void Fill(MemRef dest, T value) {
    std::fill_n(static_cast<T *>(dest.data), dest.size, value);
}

template <typename T, int Rows, int Columns, bool ColumnTranspose> auto ResolvePack(uint64_t arch) {
    using Dense = mlir::speir::ConstPackedPtr<T, mlir::speir::Tile2D<1, 1>>;
    using Packed =
        std::conditional_t<ColumnTranspose,
                           mlir::speir::PackedPtr<T, mlir::speir::Tile2D_T<Rows, Columns>, mlir::speir::ColMajor>,
                           mlir::speir::PackedPtr<T, mlir::speir::Tile2D<Rows, Columns>>>;
    return sk::get_spe_pack_function_v2<Dense, Packed>(arch);
}

template <typename T, int TileRows, int TileColumns, bool ColumnTranspose>
void Pack(const sk::spe_pack_function_def & pack,
          MemRef                            src,
          MemRef                            dst,
          const std::array<int64_t, 2> &    src_pitch,
          const std::array<int64_t, 2> &    dst_pitch,
          const std::array<int64_t, 2> &    size,
          const std::array<int64_t, 4> &    tiles,
          MemRef                            pad) {
    constexpr int bytes = sizeof(T);
    const auto    span  = [](int64_t n0, int64_t n1, const std::array<int64_t, 2> & pitch, int64_t element) {
        return detail::Add(detail::Add(detail::Multiply(n0 - 1, pitch[0]), detail::Multiply(n1 - 1, pitch[1])),
                               element);
    };
    const auto    rows       = ColumnTranspose ? tiles[1] : tiles[0];
    const auto    columns    = ColumnTranspose ? tiles[0] : tiles[1];
    constexpr int tile_bytes = TileRows * TileColumns * bytes;
    SPINE_EXPECT(size[0] > 0 && size[1] > 0 && src_pitch[0] > 0 && src_pitch[1] == bytes && tiles[0] > 0 &&
                     tiles[1] > 0 && tiles[2] == (ColumnTranspose ? TileColumns : TileRows) &&
                     tiles[3] == (ColumnTranspose ? TileRows : TileColumns) &&
                     detail::CeilDivide(size[0], TileRows) == rows &&
                     detail::CeilDivide(size[1], TileColumns) == columns && dst_pitch[1] == tile_bytes &&
                     dst_pitch[0] >= detail::Multiply(tiles[1], tile_bytes) &&
                     span(size[0], size[1], src_pitch, bytes) / bytes <= src.size &&
                     span(tiles[0], tiles[1], dst_pitch, tile_bytes) / bytes <= dst.size &&
                     pad.size >= std::max(TileRows, TileColumns),
                 "Invalid Triton pack geometry");
    pack(src.data, 0, src_pitch, dst.data, 0, dst_pitch, size, tiles, pad.data);
}

struct HeadTask {
    struct Binding {
        void *  base;
        int64_t batch_pitch, row_pitch;
    };

    spert::Context & context;
    const Binding *  bindings;
    int64_t          length, width, element_bytes, batch, head;

    int64_t Pitch(size_t port) const { return bindings[port].row_pitch; }

    MemRef Port(size_t port, int64_t row, int64_t size = -1) const {
        SPINE_EXPECT(row >= 0 && row < length, "Triton tensor row is out of bounds");
        const auto & binding   = bindings[port];
        const auto   available = (length - row - 1) * binding.row_pitch + width;
        SPINE_EXPECT(size >= -1 && size <= available, "Triton tensor slice is out of bounds");
        const auto offset = batch * binding.batch_pitch + row * binding.row_pitch + head * width;
        return Buffer(static_cast<char *>(binding.base) + offset * element_bytes, size < 0 ? available : size);
    }
};

template <size_t Inputs, size_t Outputs, typename Schedule> class HeadDispatch final : public TritonDispatch {
  public:
    HeadDispatch(const DispatchInputs & args,
                 std::string_view       name,
                 int64_t                groups,
                 int64_t                width,
                 int64_t                scratch,
                 Schedule               schedule) :
        TritonDispatch(name, Inputs, args),
        schedule_(std::move(schedule)),
        length_(args.outputs[0].shape[1]),
        width_(width),
        groups_(groups),
        tasks_(detail::Multiply(args.outputs[0].shape[0], groups)),
        bytes_(core::DTypeBytes(args.outputs[0].dtype)),
        scratch_(scratch),
        workspace_(detail::Multiply(scratch, args.options.workers)) {
        for (size_t i = 0; i < Inputs + Outputs; ++i) {
            const auto & spec   = i < Inputs ? args.inputs[i] : args.outputs[i - Inputs];
            const auto   layout = detail::Layout(spec);
            bindings_[i]        = { nullptr, layout.strides[0] / bytes_, layout.strides[1] / bytes_ };
        }
    }

    size_t WorkspaceBytes() const override { return workspace_; }

  private:
    void Execute(const Tensors &  inputs,
                 const Tensors &  outputs,
                 void *           fallback,
                 int64_t          worker,
                 int64_t          workers,
                 spert::Context & context) const override {
        auto buffers = bindings_;
        for (size_t i = 0; i < buffers.size(); ++i) {
            buffers[i].base = i < Inputs ? inputs[i]->data : outputs[i - Inputs]->data;
        }
        auto view = workspace::AlignView(context.shared_buffer());
        if (view.size < static_cast<size_t>(scratch_)) {
            SPINE_EXPECT(fallback, "Triton pipeline requires external scratch");
            view = workspace::AlignView({ static_cast<char *>(fallback) + worker * scratch_, size_t(scratch_) });
            SPINE_EXPECT(view.size >= static_cast<size_t>(scratch_) - workspace::kAlignment,
                         "Triton pipeline scratch is undersized");
        }
        for (int64_t task = worker; task < tasks_; task += workers) {
            schedule_(HeadTask{ context, buffers.data(), length_, width_, bytes_, task / groups_, task % groups_ },
                      view.data);
        }
    }

    std::array<HeadTask::Binding, Inputs + Outputs> bindings_{};
    Schedule                                        schedule_;
    int64_t                                         length_, width_, groups_, tasks_, bytes_, scratch_, workspace_;
};

template <size_t Inputs, size_t Outputs, int Bits, typename MakeSchedule>
std::unique_ptr<ComputeDispatch> BindHeadPipeline(const DispatchInputs & args,
                                                  std::string_view       name,
                                                  const char *           groups_attr,
                                                  const char *           equal_groups_attr,
                                                  int64_t                width,
                                                  int64_t                min_length,
                                                  int64_t                max_length,
                                                  MakeSchedule           make_schedule) {
    if (!HasPorts(args, Inputs, Outputs) || args.options.workers <= 0) {
        return {};
    }
    const auto   groups = args.item.GetIntAttribute(groups_attr);
    const auto & shape  = args.outputs[0].shape;
    if (shape.size() != 3 || shape[0] <= 0 || shape[1] < min_length || shape[1] > max_length || groups <= 0 ||
        groups != args.item.GetIntAttribute(equal_groups_attr, groups) || shape[2] % groups ||
        shape[2] / groups != width) {
        return {};
    }
    const auto tasks = detail::Multiply(shape[0], groups);
    if (tasks < args.options.workers || tasks % args.options.workers) {
        return {};
    }
    const auto dtype = Bits == 16 ? core::dtype::kFloat16 : core::dtype::kFloat32;
    for (size_t i = 0; i < Inputs + Outputs; ++i) {
        const auto & spec = i < Inputs ? args.inputs[i] : args.outputs[i - Inputs];
        if (spec.shape != shape || spec.dtype != dtype) {
            return {};
        }
        const auto layout = detail::Layout(spec);
        const auto pitch  = layout.strides[1] / layout.element_bytes;
        if (layout.strides[2] != layout.element_bytes || pitch > INT32_MAX ||
            (shape[1] - 1) > (INT32_MAX - width) / pitch) {
            return {};
        }
    }
    return make_schedule([&](size_t scratch_bytes, auto schedule) -> std::unique_ptr<ComputeDispatch> {
        if (scratch_bytes > INT64_MAX - workspace::kAlignment) {
            return {};
        }
        const auto stride = static_cast<int64_t>(scratch_bytes + workspace::kAlignment);
        if (size_t(stride) > args.options.shared_mem_bytes) {
            return {};
        }
        using Dispatch = HeadDispatch<Inputs, Outputs, decltype(schedule)>;
        return std::make_unique<Dispatch>(args, name, groups, width, stride, std::move(schedule));
    });
}

struct OperatorPlan {
    std::string_view op;
    std::unique_ptr<ComputeDispatch> (*bind)(const DispatchInputs &);
};

constexpr OperatorPlan kOperatorPlans[] = { SPACEMIT_TRITON_OPERATOR_PLANS };

class DispatchWithTriton final : public ComputeDispatch {
  public:
    explicit DispatchWithTriton(std::unique_ptr<ComputeDispatch> native) : native_(std::move(native)) {}

    std::string_view Name() const override { return Selected().Name(); }

    size_t WorkspaceBytes() const override { return Selected().WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        triton_.reset();
        // Run the Default bind-time checks even when a Triton plan will execute.
        native_->SetBindingsValidated(bindings_validated_);
        native_->ReDispatch(item, inputs, outputs, options);

        if (!options.use_triton) {
            return;
        }
        const auto op = item.OpType();
        for (const auto & recipe : kOperatorPlans) {
            if (recipe.op == op) {
                triton_ = recipe.bind({ item, inputs, outputs, options });
                if (triton_) {
                    triton_->SetBindingsValidated(bindings_validated_);
                    return;
                }
            }
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker,
             int64_t                         workers,
             spert::Context *                context) const override {
        Selected().Run(inputs, outputs, workspace, worker, workers, context);
    }

  private:
    const ComputeDispatch & Selected() const { return triton_ ? *triton_ : *native_; }

    std::unique_ptr<ComputeDispatch> native_, triton_;
};
}  // namespace
#endif

void ValidateTritonOperatorPlans() {
#ifdef SPACEMIT_TRITON_HAS_OPERATOR_PLANS
#ifdef SPACEMIT_TRITON_HAS_LIBRARY
    triton_kernel::Kernels().CheckPath();
#else
    SPINE_EXPECT(!*triton_kernel::KernelLibrary::RequestedPath(),
                 "SPACEMIT_EP_TRITON_LIBRARY requires a registry generated with triton_cli support");
#endif
    for (size_t i = 0; i < std::size(kOperatorPlans); ++i) {
        const auto & plan = kOperatorPlans[i];
#ifdef SPACEMIT_TRITON_HAS_PLAN_ORIGINS
        static_assert(std::size(triton_kernel::kOperatorPlanOrigins) == std::size(kOperatorPlans));
        const auto origin = triton_kernel::kOperatorPlanOrigins[i];
#else
        constexpr std::string_view origin = "<unknown>";
#endif
        SPINE_EXPECT(OperatorManager::Has(std::string(plan.op)),
                     "Triton AOT operator '{}' is not registered by Default (source '{}')", plan.op, origin);
    }
#endif
}

std::unique_ptr<ComputeDispatch> WithTritonPlans(std::unique_ptr<ComputeDispatch> native) {
#ifdef SPACEMIT_TRITON_HAS_OPERATOR_PLANS
    if (native) {
        return std::make_unique<DispatchWithTriton>(std::move(native));
    }
#endif
    return native;
}
}  // namespace spacemit::operator_impl
