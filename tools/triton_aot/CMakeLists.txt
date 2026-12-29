# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

# The K3 compiler runs independently of the host build and the EP runtime.
set(_modules export.py operator_registry.py spacemit_triton_aot.py)
foreach(_file IN ITEMS triton_cli ${_modules})
  configure_file(${_file} ${_file} COPYONLY)
endforeach()
install(PROGRAMS triton_cli DESTINATION tools/triton_aot)
install(FILES ${_modules} DESTINATION tools/triton_aot)
