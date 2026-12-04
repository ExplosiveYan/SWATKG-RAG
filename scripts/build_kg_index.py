"""Build the dense entity index for a KG file (small batches; GPU if available)."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_embeddings import _encode_entities

kg_path = Path(sys.argv[1]); out = Path(sys.argv[2]); device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
model = Path(os.environ.get("SWAT_EMBED_MODEL_PATH", "models/Qwen3-Embedding-0.6B"))
ents = json.loads(kg_path.read_text(encoding="utf-8"))["graph"]["entities"]
out.mkdir(parents=True, exist_ok=True)
t = time.time()
for kind, name in (("File", "file_embeddings.npz"), ("Parameter", "parameter_embeddings.npz")):
    sub = [e for e in ents if e.get("type") == kind]
    idx = _encode_entities(sub, model_path=model, batch_size=8, device=device)
    idx.save(out / name)
    print(kind, len(idx.ids), idx.embeddings.shape, flush=True)
print("INDEX_DONE", round(time.time() - t, 1))
