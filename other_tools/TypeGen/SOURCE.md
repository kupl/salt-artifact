# Source provenance

Adapted TypeGen runner from the local experiment toolchain, based on [JohnnyPeng18/TypeGen](https://github.com/JohnnyPeng18/TypeGen). The source snapshot hashes before portability edits are:

- `typybench_vllm_pipeline.py`: `70e293f57167f249e76e07b530e0ef727ebec1dd7202227ca43ada8e8e68e8aa`
- `inference_gptoss.py`: `e55da8baf8f73903e8b89b05e3491ac999ba1817cee18819fdba184f2f3610c4`
- `ast_operation.py`: `2a5aa9637cb8a6f8e768478d49f5d0ba7ff2c4a9c2b506518d2dd30b0774bf14`

Changes in this package replace the default lab endpoint with localhost and require the static slicer for inference. No prediction policy is changed.
