The [1.31.1+spacemit.a0 source tree](https://github.com/spacemit-com/onnxruntime/tree/c1b04b9e93ff0afbbff9e7675397a2bc0506b9c2)
provides LICENSE and ThirdPartyNotices.txt verbatim. The three SDK archives
pinned in cmake/deps.txt omit both files. When updating those pins, check
the archives for notices first. Refresh these fallback files and the SHA-256
of each unstripped lib/libonnxruntime.so only for matching SDKs.
