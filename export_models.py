"""
Export ArcFace and FaceNet ONNX models for the FaceRecognition pipeline.

Usage:
    pip install insightface onnxruntime facenet-pytorch torch
    python export_models.py

Outputs:
    models/arcface.onnx   — ArcFace (512-D, 112x112 input)
    models/facenet.onnx   — FaceNet InceptionResNetV1 (512-D, 160x160 input)
"""

import os
import sys
import shutil

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def export_arcface():
    """Export ArcFace model from InsightFace buffalo_l pack."""
    arcface_path = os.path.join(MODELS_DIR, "arcface.onnx")
    if os.path.exists(arcface_path):
        print(f"[SKIP] ArcFace model already exists: {arcface_path}")
        return True

    print("[+] Exporting ArcFace model from InsightFace...")
    try:
        import insightface
        from insightface.app import FaceAnalysis

        # Download the buffalo_l model pack (contains ArcFace recognition model)
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1)

        # Find the recognition model in the downloaded pack
        rec_model = None
        for model in app.models.values():
            if hasattr(model, "input_size") and model.input_size == (112, 112):
                rec_model = model
                break

        if rec_model is None:
            # Fallback: try to find the .onnx file in the insightface cache
            home = os.path.expanduser("~")
            cache_dir = os.path.join(home, ".insightface", "models", "buffalo_l")
            for f in os.listdir(cache_dir):
                if "w600k" in f.lower() and f.endswith(".onnx"):
                    src = os.path.join(cache_dir, f)
                    shutil.copy2(src, arcface_path)
                    print(f"[+] ArcFace model copied from cache: {src}")
                    return True

        # If we found the model object, copy its model file
        if rec_model is not None and hasattr(rec_model, "model_file"):
            shutil.copy2(rec_model.model_file, arcface_path)
            print(f"[+] ArcFace model exported: {arcface_path}")
            return True

        # Last resort: search insightface cache directory
        home = os.path.expanduser("~")
        cache_dir = os.path.join(home, ".insightface", "models", "buffalo_l")
        if os.path.isdir(cache_dir):
            for f in os.listdir(cache_dir):
                if "w600k" in f.lower() and f.endswith(".onnx"):
                    src = os.path.join(cache_dir, f)
                    shutil.copy2(src, arcface_path)
                    print(f"[+] ArcFace model copied from cache: {src}")
                    return True

        print("[-] Could not locate ArcFace recognition model in buffalo_l pack.")
        return False

    except ImportError:
        print("[-] insightface not installed. Run: pip install insightface onnxruntime")
        return False
    except Exception as e:
        print(f"[-] ArcFace export failed: {e}")
        return False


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

    arc_ok = export_arcface()
    fn_ok = export_facenet()

    print("\n" + "=" * 50)
    if arc_ok and fn_ok:
        print("[+] All models ready in models/ directory!")
    else:
        print("[-] Some models failed to export. Check errors above.")
        sys.exit(1)
