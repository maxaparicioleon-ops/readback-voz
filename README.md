# Readback

Entrenador de inglés hablado que corre en el navegador: graba con el micrófono, escribe lo que dijiste y mide muletillas, ritmo, pausas, tono y qué palabras no se entendieron. El audio se analiza en el dispositivo y no se sube.

## Créditos

- Reconocimiento de voz: `stt_en_conformer_ctc_small`, de NVIDIA NeMo, convertido a ONNX por k2-fsa/sherpa-onnx. El modelo está dividido en partes y codificado en base64, sin cambios en sus pesos.
- Ejecución en el navegador: ONNX Runtime Web, de Microsoft (MIT).
