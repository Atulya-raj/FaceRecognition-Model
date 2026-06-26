"""
Export FaceNet ONNX models for the FaceRecognition pipeline.

Usage:
    pip install facenet-pytorch torch
    python export_models.py

Outputs:
    models/facenet.onnx   — FaceNet InceptionResNetV1 (512-D, 160x160 input)
"""

import os
import sys
import shutil

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def export_facenet():
    """Export FaceNet InceptionResNetV1 (VGGFace2) to ONNX."""
    facenet_path = os.path.join(MODELS_DIR, "facenet.onnx")
    if os.path.exists(facenet_path):
        print(f"[SKIP] FaceNet model already exists: {facenet_path}")
        return True

    print("[+] Exporting FaceNet model from facenet-pytorch...")
    try:
        import torch
        from facenet_pytorch import InceptionResnetV1

        # Load pretrained FaceNet (VGGFace2 → 512-D embeddings)
        model = InceptionResnetV1(pretrained="vggface2").eval()

        # Dummy input: batch=1, channels=3, height=160, width=160
        dummy_input = torch.randn(1, 3, 160, 160)

        # Export to ONNX
        torch.onnx.export(
            model,
            dummy_input,
            facenet_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
        )
        print(f"[+] FaceNet model exported: {facenet_path}")
        return True

    except ImportError:
        print("[-] facenet-pytorch or torch not installed. Run: pip install facenet-pytorch torch")
        return False
    except Exception as e:
        print(f"[-] FaceNet export failed: {e}")
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("Face Embedding Model Exporter")
    print("=" * 50)

    fn_ok = export_facenet()

    print("\n" + "=" * 50)
    if fn_ok:
        print("[+] All models ready in models/ directory!")
    else:
        print("[-] Some models failed to export. Check errors above.")
        sys.exit(1)
