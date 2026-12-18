"""Speech and model runtimes: one adapter per engine, file format or protocol, never per model.

    ctranslate2   any Whisper-family speech-to-text model
    onnx          ONNX text-to-speech, with a small family spec per model family (Kokoro)
    openai_http   any OpenAI-compatible endpoint: chat, speech-to-text, text-to-speech

These need `pip install "fusion-runtime-core[speech]"`. Each implements the contract in
fusion_runtime_core.contract. `fusion_runtime_core.models` finds, downloads and opens them by name.
"""
