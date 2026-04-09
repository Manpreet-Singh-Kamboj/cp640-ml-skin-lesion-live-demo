import { useCallback, useState } from "react";
import "./App.css";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:4000";

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [drag, setDrag] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const clearPreview = useCallback(() => {
    if (preview) URL.revokeObjectURL(preview);
  }, [preview]);

  const setImageFile = useCallback(
    (f) => {
      if (!f || !f.type.startsWith("image/")) return;
      clearPreview();
      setFile(f);
      setPreview(URL.createObjectURL(f));
      setResult(null);
      setError(null);
    },
    [clearPreview],
  );

  function onFileChange(e) {
    setImageFile(e.target.files?.[0]);
  }

  function onDrop(e) {
    e.preventDefault();
    setDrag(false);
    setImageFile(e.dataTransfer.files?.[0]);
  }

  async function onSubmit(e) {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    const fd = new FormData();
    fd.append("image", file);
    try {
      const res = await fetch(`${API}/predict`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      setResult(data);
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      setLoading(false);
    }
  }

  function onClear() {
    clearPreview();
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
  }

  const probs = result?.probabilities_7
    ? Object.entries(result.probabilities_7).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="app">
      <div className="bg-blob" aria-hidden />
      <div className="bg-blob bg-blob-2" aria-hidden />

      <header className="app-header">
        <p className="eyebrow">HAM10000 · 5-model ensemble</p>
        <h1>Skin lesion classification</h1>
        <p className="lead">
          Upload a dermatoscopic image. Five checkpoints average softmax
          probabilities for the final prediction and uncertainty.
        </p>
      </header>

      <section className="card">
        <div
          className={`dropzone${drag ? " drag" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={onDrop}
        >
          <label className="dropzone-label">
            <input
              type="file"
              accept="image/*"
              onChange={onFileChange}
              aria-label="Choose dermatoscopic image"
            />
            <span className="dropzone-icon" aria-hidden>
              <svg width="40" height="40" viewBox="0 0 24 24" fill="none">
                <path
                  d="M12 16V8m0 0l4 4m-4-4L8 12M5 19h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
            <span className="dropzone-title">Drop an image here</span>
            <span className="dropzone-hint">or click to browse · PNG, JPG</span>
          </label>
        </div>

        {preview && (
          <div className="preview-panel">
            <img src={preview} alt="Selected lesion preview" />
          </div>
        )}

        <div className="actions">
          <button
            type="button"
            className="btn btn-primary"
            disabled={!file || loading}
            onClick={onSubmit}
          >
            {loading ? "Analyzing…" : "Run inference"}
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            disabled={!file && !preview}
            onClick={onClear}
          >
            Clear
          </button>
          {loading && (
            <span className="status">
              <span className="spinner" aria-hidden />
              Running ensemble…
            </span>
          )}
        </div>

        {error && (
          <div className="alert" role="alert">
            {error}
          </div>
        )}
      </section>

      {result && (
        <>
          <section className="card results">
            <div className="results-top">
              <div>
                <span className="badge">Predicted class</span>
                <p className="pred-class">{result.predicted_class}</p>
              </div>
              <div className="stat-pills">
                <div className="pill">
                  <span className="pill-label">Melanoma prob (mean)</span>
                  <span className="pill-value">
                    {(result.melanoma_probability_mean * 100).toFixed(1)}%
                  </span>
                </div>
                {result.melanoma_probability_variance != null && (
                  <div className="pill pill-muted">
                    <span className="pill-label">Variance (models)</span>
                    <span className="pill-value mono">
                      {Number(
                        result.melanoma_probability_variance,
                      ).toExponential(2)}
                    </span>
                  </div>
                )}
              </div>
            </div>
          </section>

          <section className="card chart-card">
            <div className="chart-header">
              <h2 className="chart-title">Class probabilities</h2>
              <p className="chart-sub">
                Ensemble mean · predicted class highlighted
              </p>
            </div>
            <ul className="prob-list" aria-label="Class probabilities">
              {probs.map(([name, p]) => (
                <li key={name} className="prob-row">
                  <span className="prob-name">{name}</span>
                  <div className="prob-bar-wrap">
                    <div
                      className="prob-bar"
                      style={{ width: `${Math.min(100, p * 100)}%` }}
                    />
                  </div>
                  <span className="prob-pct">{(p * 100).toFixed(1)}%</span>
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
