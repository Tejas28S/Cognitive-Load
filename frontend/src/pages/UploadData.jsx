import { useRef, useState } from "react";
import { uploadCsv, uploadMat, uploadTemplateUrl, uploadUniversal } from "../api/client";
import ExportMenu from "../components/ExportMenu";
import PredictionReport from "../components/PredictionReport";
import { stampFilename } from "../lib/exportData";
import { CLASS_COLORS, CLASS_NAMES } from "../constants";
import { useModelVersion } from "../lib/modelVersion";

// Compact 3-segment probability bar for a table row.
function MiniProb({ probabilities, classNames = CLASS_NAMES }) {
  return (
    <div style={{ display: "flex", height: 14, borderRadius: 4, overflow: "hidden", minWidth: 120 }}>
      {classNames.map((c) => (
        <div
          key={c}
          title={`${c}: ${((probabilities[c] ?? 0) * 100).toFixed(1)}%`}
          style={{ width: `${(probabilities[c] ?? 0) * 100}%`, background: CLASS_COLORS[c] }}
        />
      ))}
    </div>
  );
}

function ClassDistribution({ dist, total, classNames = CLASS_NAMES }) {
  return (
    <div style={{ display: "grid", gap: 8 }}>
      {classNames.map((c) => {
        const n = dist[c] ?? 0;
        const pct = total ? (n / total) * 100 : 0;
        return (
          <div key={c} style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ width: 70, fontSize: 13, fontWeight: 600, color: CLASS_COLORS[c] }}>{c}</span>
            <div style={{ flex: 1, height: 18, background: "var(--surface-2)", borderRadius: 5, overflow: "hidden" }}>
              <div style={{ width: `${pct}%`, height: "100%", background: CLASS_COLORS[c] }} />
            </div>
            <span style={{ width: 74, textAlign: "right", fontSize: 13, fontVariantNumeric: "tabular-nums" }}>
              {n} ({pct.toFixed(0)}%)
            </span>
          </div>
        );
      })}
    </div>
  );
}

// The universal endpoint answers in its own shape (n_rows, distribution, row,
// true_label as an index). Map it onto the shape the summary and table use.
function adaptUniversal(data) {
  const short = Object.keys(data.distribution || {});
  return {
    ...data,
    universal: true,
    classNames: short,
    summary: {
      rows_processed: data.n_rows,
      accuracy_vs_uploaded_labels: data.accuracy_vs_uploaded_labels,
      class_distribution: data.distribution,
      unexpected_columns: [],
    },
    normalization: data.normalization_mode,
    normalization_note:
      data.normalization_mode === "per_subject"
        ? null
        : "No subject id was found, so the whole upload was normalised as one group.",
    served_model_label: data.model_used_label || data.model_version,
    predictions: (data.predictions || []).map((r) => ({
      ...r,
      row_index: r.row,
      true_label_name: r.true_label == null ? null : short[r.true_label] ?? null,
    })),
  };
}

function RoutingSteps({ routing }) {
  if (!routing || routing.length === 0) return null;
  return (
    <ol style={{ margin: "6px 0 0", paddingLeft: 18, fontSize: "0.85rem", color: "var(--ink-2)" }}>
      {routing.map((s, i) => (
        <li key={i} style={{ marginBottom: 4 }}>
          <strong style={{ color: "var(--ink)" }}>{s.label}</strong>:{" "}
          {s.outcome === "answered" ? "answered" : `declined (${s.message || s.error_code})`}
        </li>
      ))}
    </ol>
  );
}

function UniversalDetails({ result }) {
  const fs = result.feature_space;
  const align = fs?.alignment;
  const warnings = result.warnings || [];
  return (
    <div className="card" style={{ marginBottom: 20 }}>
      <h2>Which model answered</h2>
      <div style={{ display: "grid", gap: 6, marginBottom: 8 }}>
        <Row label="Model used" value={result.model_used_label || result.model_version} />
        <Row label="Coverage verdict" value={result.verdict} />
        {result.source?.detected_dataset && <Row label="Detected dataset" value={result.source.detected_dataset} />}
        {fs && <Row label="Feature space" value={`Common Montage Space (${fs.eeg_electrodes.length} EEG electrodes + prefrontal fNIRS)`} />}
        {fs && <Row label="Windows" value={`${fs.n_windows} × ${fs.window_sec} s (${fs.windowing === "block_locked" ? "locked to task blocks" : "whole recording"})`} />}
        {align && (
          <Row
            label="EEG–fNIRS alignment"
            value={align.status === "validated"
              ? `validated (block spacing agrees within ${align.max_gap_mismatch_sec} s)`
              : "could not be validated"}
          />
        )}
      </div>
      <RoutingSteps routing={result.routing} />
      {warnings.length > 0 && (
        <details style={{ marginTop: 10, fontSize: "0.82rem" }}>
          <summary className="muted" style={{ cursor: "pointer" }}>{warnings.length} note(s) from the ingestion layer</summary>
          <ul style={{ paddingLeft: 18, color: "var(--ink-2)" }}>
            {warnings.map((w, i) => <li key={i}>{w}</li>)}
          </ul>
        </details>
      )}
    </div>
  );
}

export default function UploadData() {
  const { version, classNames } = useModelVersion();
  const [file, setFile] = useState(null);
  
  // New state for raw mat uploads
  const [eegFile, setEegFile] = useState(null);
  const [nirsFile, setNirsFile] = useState(null);
  const [universalFiles, setUniversalFiles] = useState([]);
  const [uploadMode, setUploadMode] = useState("csv"); // 'csv', 'mat', or 'universal'

  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [reportRowIndex, setReportRowIndex] = useState(null);
  const inputRef = useRef(null);
  const eegInputRef = useRef(null);
  const nirsInputRef = useRef(null);
  const universalInputRef = useRef(null);

  const onUploadCsv = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    setResult(null);
    setReportRowIndex(null);
    try {
      const data = await uploadCsv(file, version);
      setResult(data);
    } catch (e) {
      const detail = e?.response?.data?.detail;
      if (detail && typeof detail === "object") {
        setError({
          message: detail.message,
          missing: detail.missing_required || [],
          unexpected: detail.unexpected_columns || [],
        });
      } else {
        setError({ message: detail || e?.message || "Upload failed", missing: [], unexpected: [] });
      }
    } finally {
      setBusy(false);
    }
  };

  const onUploadMat = async () => {
    if (!eegFile || !nirsFile) return;
    setBusy(true);
    setError(null);
    setResult(null);
    setReportRowIndex(null);
    try {
      const data = await uploadMat(eegFile, nirsFile, version);
      setResult(data);
    } catch (e) {
      const detail = e?.response?.data?.detail;
      if (detail && typeof detail === "object") {
        setError({
          message: detail.message,
          missing: detail.missing_required || [],
          unexpected: detail.unexpected_columns || [],
        });
      } else {
        setError({ message: detail || e?.message || "Upload failed", missing: [], unexpected: [] });
      }
    } finally {
      setBusy(false);
    }
  };

  const onUploadUniversal = async () => {
    if (!universalFiles || universalFiles.length === 0) return;
    setBusy(true);
    setError(null);
    setResult(null);
    setReportRowIndex(null);
    try {
      // "auto": the full-montage model first, then the cross-dataset model if the
      // montage does not match. The response says which one answered.
      const data = await uploadUniversal(universalFiles, "", "auto");
      setResult(adaptUniversal(data));
    } catch (e) {
      const detail = e?.response?.data?.detail;
      if (detail && typeof detail === "object") {
        setError({
          message: detail.message,
          missing: detail.missing_required || detail.detail?.missing_required || [],
          unexpected: detail.unexpected_columns || [],
          routing: detail.routing || [],
        });
      } else {
        setError({ message: detail || e?.message || "Upload failed", missing: [], unexpected: [] });
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="container">
      <div className="page-header">
        <div className="eyebrow eyebrow--accent" style={{ marginBottom: 8 }}>Live demo</div>
        <h1>Upload Data</h1>
        <p>
          Upload either a CSV of <strong>already-extracted features</strong>, or raw <strong>.mat recordings</strong> (EEG and fNIRS) to have the features extracted automatically on the server.
        </p>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 12, marginBottom: 24 }}>
        <button className={`btn ${uploadMode === 'csv' ? 'btn-solid' : 'btn-outline'}`} onClick={() => { setUploadMode('csv'); setResult(null); setError(null); }}>Feature CSV</button>
        <button className={`btn ${uploadMode === 'mat' ? 'btn-solid' : 'btn-outline'}`} onClick={() => { setUploadMode('mat'); setResult(null); setError(null); }}>Raw .mat recording</button>
        <button className={`btn ${uploadMode === 'universal' ? 'btn-solid' : 'btn-outline'}`} onClick={() => { setUploadMode('universal'); setResult(null); setError(null); }}>Any dataset</button>
      </div>

      {uploadMode === "csv" && (
        <div className="note" style={{ marginBottom: 20 }}>
          This expects already-extracted features in the project's format
          (<strong>540 EEG + 936 fNIRS (HbO + HbR) columns</strong>, plus <span className="mono">subject_id</span> and
          optionally <span className="mono">Cognitive_Load</span>). The exact
          required columns live in <span className="mono">feature_schema.json</span>;
          download a ready-made example below rather than hand-building a CSV.
        </div>
      )}
      
      {uploadMode === "mat" && (
        <div className="note" style={{ marginBottom: 20 }}>
          Upload two continuous recordings (<strong>cnt_nback.mat</strong>) from the TU Berlin dataset - one for EEG and one for fNIRS. The server will dynamically extract sliding windows (Power Spectral Densities and Slopes) before running the prediction. This process can take a few minutes.
        </div>
      )}

      {uploadMode === "csv" && (
        <div className="card" style={{ marginBottom: 20 }}>
          <div 
            className="card-flat" 
            style={{ 
              border: "2px dashed var(--border-strong)", 
              borderRadius: "var(--r)",
              textAlign: "center", 
              padding: "40px 20px",
              cursor: "pointer",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 12,
              transition: "background 0.2s, border-color 0.2s",
              marginBottom: 20
            }}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); e.currentTarget.style.borderColor = "var(--accent)"; e.currentTarget.style.background = "var(--accent-soft)"; }}
            onDragLeave={(e) => { e.preventDefault(); e.currentTarget.style.borderColor = "var(--border-strong)"; e.currentTarget.style.background = "var(--surface-2)"; }}
            onDrop={(e) => { 
              e.preventDefault(); 
              e.currentTarget.style.borderColor = "var(--border-strong)"; 
              e.currentTarget.style.background = "var(--surface-2)";
              if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                setFile(e.dataTransfer.files[0]);
                setResult(null);
                setError(null);
              }
            }}
          >
            <div style={{ background: "var(--surface)", width: 48, height: 48, borderRadius: "50%", display: "flex", alignItems: "center", justifyContent: "center", boxShadow: "var(--shadow-sm)" }}>
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="17 8 12 3 7 8"></polyline>
                <line x1="12" y1="3" x2="12" y2="15"></line>
              </svg>
            </div>
            <div style={{ fontSize: "1.05rem" }}>
              <span style={{ fontWeight: 600, color: "var(--accent)" }}>Click to browse</span>
              <span style={{ color: "var(--ink-2)", marginLeft: 6 }}>or drag CSV here</span>
            </div>
            {file && (
              <div className="badge" style={{ background: "var(--surface)", border: "1px solid var(--border)", padding: "6px 12px", marginTop: 4 }}>
                Selected: <span style={{ fontWeight: 600, color: "var(--ink)", marginLeft: 4 }}>{file.name}</span>
              </div>
            )}
            <input
              ref={inputRef}
              type="file"
              accept=".csv"
              style={{ display: "none" }}
              onChange={(e) => {
                setFile(e.target.files?.[0] || null);
                setResult(null);
                setError(null);
              }}
            />
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 16 }}>
            <button className="btn btn-solid" disabled={!file || busy} onClick={onUploadCsv}>
              {busy ? "Processing CSV…" : "Upload & Predict"}
            </button>
            <a href={uploadTemplateUrl(version)} className="btn btn-outline" download="upload_template.csv" style={{ fontSize: "0.9rem" }}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
              Download CSV Template
            </a>
          </div>
        </div>
      )}

      {uploadMode === "mat" && (
        <div className="card" style={{ marginBottom: 20 }}>
          <div className="grid grid-2" style={{ gap: 16, marginBottom: 20 }}>
            {/* EEG Upload Block */}
            <div 
              className="card-flat" 
              style={{ 
                border: "2px dashed var(--border-strong)", 
                borderRadius: "var(--r)",
                textAlign: "center", 
                padding: "20px",
                cursor: "pointer",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 8,
                background: "var(--surface-2)"
              }}
              onClick={() => eegInputRef.current?.click()}
            >
              <div style={{ fontWeight: 600, color: "var(--accent)" }}>EEG File (.mat)</div>
              {eegFile ? (
                <div className="badge">{eegFile.name}</div>
              ) : (
                <div style={{ fontSize: "0.9rem", color: "var(--ink-2)" }}>Click to select</div>
              )}
              <input
                ref={eegInputRef}
                type="file"
                accept=".mat"
                style={{ display: "none" }}
                onChange={(e) => {
                  setEegFile(e.target.files?.[0] || null);
                  setResult(null);
                  setError(null);
                }}
              />
            </div>
            
            {/* fNIRS Upload Block */}
            <div 
              className="card-flat" 
              style={{ 
                border: "2px dashed var(--border-strong)", 
                borderRadius: "var(--r)",
                textAlign: "center", 
                padding: "20px",
                cursor: "pointer",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 8,
                background: "var(--surface-2)"
              }}
              onClick={() => nirsInputRef.current?.click()}
            >
              <div style={{ fontWeight: 600, color: "var(--accent)" }}>fNIRS File (.mat)</div>
              {nirsFile ? (
                <div className="badge">{nirsFile.name}</div>
              ) : (
                <div style={{ fontSize: "0.9rem", color: "var(--ink-2)" }}>Click to select</div>
              )}
              <input
                ref={nirsInputRef}
                type="file"
                accept=".mat"
                style={{ display: "none" }}
                onChange={(e) => {
                  setNirsFile(e.target.files?.[0] || null);
                  setResult(null);
                  setError(null);
                }}
              />
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 16 }}>
            <button className="btn btn-solid" disabled={!eegFile || !nirsFile || busy} onClick={onUploadMat}>
              {busy ? "Extracting & Predicting…" : "Upload & Predict"}
            </button>
          </div>
        </div>
      )}

      {uploadMode === "universal" && (
        <div className="note" style={{ marginBottom: 20 }}>
          Upload data from <strong>any supported dataset</strong> (e.g. Stroop, TU Berlin) in .csv, .mat, .edf, etc. For a raw recording, select the EEG file and the fNIRS file together. The server detects the dataset and tries the full-montage model first; if the sensor layout does not match it, the <strong>cross-dataset model</strong> (trained on TU Berlin using only the 14 EEG electrodes and prefrontal fNIRS that most datasets share) answers instead. The result says which model was used.
        </div>
      )}

      {uploadMode === "universal" && (
        <div className="card" style={{ marginBottom: 20 }}>
          <div 
            className="card-flat" 
            style={{ 
              border: "2px dashed var(--border-strong)", 
              borderRadius: "var(--r)",
              textAlign: "center", 
              padding: "40px 20px",
              cursor: "pointer",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 12,
              transition: "background 0.2s, border-color 0.2s",
              marginBottom: 20
            }}
            onClick={() => universalInputRef.current?.click()}
          >
            <div style={{ background: "var(--surface)", width: 48, height: 48, borderRadius: "50%", display: "flex", alignItems: "center", justifyContent: "center", boxShadow: "var(--shadow-sm)" }}>
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="17 8 12 3 7 8"></polyline>
                <line x1="12" y1="3" x2="12" y2="15"></line>
              </svg>
            </div>
            <div style={{ fontSize: "1.05rem" }}>
              <span style={{ fontWeight: 600, color: "var(--accent)" }}>Click to browse</span>
              <span style={{ color: "var(--ink-2)", marginLeft: 6 }}>or select multiple files</span>
            </div>
            {universalFiles.length > 0 && (
              <div className="badge" style={{ background: "var(--surface)", border: "1px solid var(--border)", padding: "6px 12px", marginTop: 4 }}>
                Selected: <span style={{ fontWeight: 600, color: "var(--ink)", marginLeft: 4 }}>{universalFiles.length} file(s)</span>
              </div>
            )}
            <input
              ref={universalInputRef}
              type="file"
              multiple
              style={{ display: "none" }}
              onChange={(e) => {
                setUniversalFiles(Array.from(e.target.files || []));
                setResult(null);
                setError(null);
              }}
            />
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 16 }}>
            <button className="btn btn-solid" disabled={universalFiles.length === 0 || busy} onClick={onUploadUniversal}>
              {busy ? "Processing Dataset…" : "Upload & Predict"}
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="card" style={{ borderColor: "#fca5a5", marginBottom: 20 }}>
          <h3 style={{ color: "#b91c1c", marginTop: 0 }}>Upload rejected</h3>
          <p style={{ color: "var(--ink-2)" }}>{error.message}</p>
          <RoutingSteps routing={error.routing} />
          {error.missing.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, fontSize: "0.85rem", marginBottom: 4 }}>
                Missing required columns ({error.missing.length} shown up to 50):
              </div>
              <div className="mono" style={{ fontSize: "0.78rem", color: "#b91c1c", wordBreak: "break-word" }}>
                {error.missing.join(", ")}
              </div>
            </div>
          )}
        </div>
      )}

      {result && (
        <>
          {result.universal && <UniversalDetails result={result} />}
          <div className="card" style={{ marginBottom: 20 }}>
            <h2>Summary</h2>
            <div className="grid grid-2" style={{ alignItems: "start" }}>
              <div>
                <div style={{ display: "grid", gap: 6, marginBottom: 12 }}>
                  <Row label="Rows processed" value={result.summary.rows_processed} />
                  <Row
                    label="Accuracy vs uploaded labels"
                    value={
                      result.summary.accuracy_vs_uploaded_labels == null
                        ? "- (no label column)"
                        : `${(result.summary.accuracy_vs_uploaded_labels * 100).toFixed(1)}%`
                    }
                  />
                  <Row label="Served model" value={result.served_model_label || result.served_model} />
                </div>
                {result.normalization !== "per_subject" && (
                  <div className="note" style={{ fontSize: "0.82rem" }}>
                    {result.normalization_note}
                  </div>
                )}
                {result.summary.unexpected_columns?.length > 0 && (
                  <div className="note info" style={{ fontSize: "0.8rem", marginTop: 10 }}>
                    {result.summary.unexpected_columns.length} unrecognized column(s)
                    were ignored (e.g. {result.summary.unexpected_columns.slice(0, 3).join(", ")}
                    …).
                  </div>
                )}
              </div>
              <div>
                <div style={{ fontSize: "0.82rem", fontWeight: 600, color: "var(--ink-2)", marginBottom: 10 }}>
                  Predicted class distribution
                </div>
                <ClassDistribution
                  classNames={(result?.universal ? result.classNames : classNames) || undefined}
                  dist={result.summary.class_distribution}
                  total={result.summary.rows_processed}
                />
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-toolbar">
              <h2 style={{ margin: 0 }}>Per-row predictions</h2>
              <ExportMenu
                csvRows={result.predictions.map((r) => ({
                  row_index: r.row_index,
                  subject_id: r.subject_id ?? "",
                  predicted_label: r.predicted_label,
                  true_label: r.true_label_name ?? "",
                  p_low: r.probabilities?.Low,
                  p_medium: r.probabilities?.Medium,
                  p_high: r.probabilities?.High,
                }))}
                jsonData={result}
                filename={stampFilename(["upload-predictions"])}
              />
            </div>
            <div className="chart-wrap" style={{ maxHeight: 460, overflowY: "auto" }}>
              <table className="data">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Subject</th>
                    <th>Predicted</th>
                    <th>Probabilities [L·M·H]</th>
                    <th>True label</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {result.predictions.map((r) => (
                    <tr key={r.row_index} className={reportRowIndex === r.row_index ? "is-best" : undefined}>
                      <td>{r.row_index}</td>
                      <td>{r.subject_id ?? "-"}</td>
                      <td style={{ textAlign: "left" }}>
                        <span
                          className="badge"
                          style={{ background: CLASS_COLORS[r.predicted_label], color: "#fff" }}
                        >
                          {r.predicted_label}
                        </span>
                      </td>
                      <td style={{ textAlign: "left" }}>
                        <MiniProb probabilities={r.probabilities} classNames={(result?.universal ? result.classNames : classNames) || undefined} />
                      </td>
                      <td
                        style={{
                          textAlign: "left",
                          color: r.true_label_name ? CLASS_COLORS[r.true_label_name] : "var(--ink-muted)",
                          fontWeight: r.true_label_name ? 600 : 400,
                        }}
                      >
                        {r.true_label_name ?? "-"}
                      </td>
                      <td style={{ textAlign: "left" }}>
                        <button
                          className="btn btn-ghost"
                          style={{ padding: "3px 10px", fontSize: "0.78rem" }}
                          onClick={() =>
                            setReportRowIndex(reportRowIndex === r.row_index ? null : r.row_index)
                          }
                        >
                          {reportRowIndex === r.row_index ? "Hide report" : "Report"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {reportRowIndex != null && (() => {
            const row = result.predictions.find((r) => r.row_index === reportRowIndex);
            if (!row) return null;
            return (
              <PredictionReport
                result={{ ...row, window_index: row.row_index, subject_id: row.subject_id ?? "N/A" }}
                classNames={classNames}
                label="Upload"
                version={version}
              />
            );
          })()}
        </>
      )}
    </div>
  );
}

function Row({ label, value }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.9rem", padding: "4px 0" }}>
      <span className="muted">{label}</span>
      <strong style={{ fontVariantNumeric: "tabular-nums" }}>{value}</strong>
    </div>
  );
}
