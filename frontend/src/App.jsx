import React, { useState, useEffect, useRef, useCallback } from 'react';

const API_BASE = "";  // Uses Vite proxy — requests to /v1/* go to localhost:8000

const styles = {
  app: {
    minHeight: '100vh',
    background: '#0a0a0f',
    color: '#e0e0e8',
    fontFamily: '"JetBrains Mono", "Fira Code", monospace',
  },
  header: {
    padding: '24px 40px',
    borderBottom: '1px solid #1a1a2e',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    background: '#0d0d14',
  },
  title: { fontSize: '20px', fontWeight: 700, color: '#00ff88', letterSpacing: '0.5px' },
  subtitle: { fontSize: '12px', color: '#555', marginTop: 4 },
  status: { display: 'flex', alignItems: 'center', gap: 8, fontSize: '12px', color: '#888' },
  statusDot: (ok) => ({
    width: 8, height: 8, borderRadius: '50%',
    background: ok ? '#00ff88' : '#ff4444',
    boxShadow: ok ? '0 0 8px #00ff8866' : '0 0 8px #ff444466',
  }),
  main: { display: 'grid', gridTemplateColumns: '320px 1fr', minHeight: 'calc(100vh - 73px)' },
  sidebar: {
    borderRight: '1px solid #1a1a2e', padding: '24px 20px',
    display: 'flex', flexDirection: 'column', gap: 20, overflowY: 'auto',
  },
  section: { display: 'flex', flexDirection: 'column', gap: 8 },
  sectionTitle: {
    fontSize: '11px', fontWeight: 600, textTransform: 'uppercase',
    letterSpacing: '1.5px', color: '#666',
  },
  select: {
    background: '#12121c', border: '1px solid #2a2a3e', borderRadius: 6,
    padding: '10px 12px', color: '#e0e0e8', fontSize: '13px',
    fontFamily: 'inherit', outline: 'none', cursor: 'pointer',
  },
  slider: { width: '100%', accentColor: '#00ff88' },
  sliderLabel: { display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: '#888' },
  dropzone: (active) => ({
    border: `2px dashed ${active ? '#00ff88' : '#2a2a3e'}`,
    borderRadius: 8, padding: '32px 16px', textAlign: 'center',
    cursor: 'pointer', transition: 'all 0.2s',
    background: active ? '#00ff8808' : 'transparent',
  }),
  dropText: { fontSize: '13px', color: '#888', lineHeight: 1.6 },
  btn: (v = 'primary', dis = false) => ({
    padding: '12px 20px', borderRadius: 6, border: 'none', fontFamily: 'inherit',
    fontSize: '13px', fontWeight: 600, cursor: dis ? 'not-allowed' : 'pointer',
    transition: 'all 0.2s', opacity: dis ? 0.4 : 1,
    ...(v === 'primary'
      ? { background: '#00ff88', color: '#0a0a0f' }
      : { background: '#1a1a2e', color: '#e0e0e8' }),
  }),
  content: { padding: '24px 32px', display: 'flex', flexDirection: 'column', gap: 20 },
  imgBox: {
    position: 'relative', background: '#12121c', borderRadius: 8,
    overflow: 'hidden', border: '1px solid #1a1a2e',
    display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: 400,
  },
  img: { maxWidth: '100%', maxHeight: '70vh', objectFit: 'contain' },
  statsBar: { display: 'flex', gap: 16, flexWrap: 'wrap' },
  stat: {
    background: '#12121c', border: '1px solid #1a1a2e', borderRadius: 8,
    padding: '14px 20px', minWidth: 140, flex: 1,
  },
  statLabel: { fontSize: '10px', textTransform: 'uppercase', letterSpacing: '1px', color: '#666', marginBottom: 4 },
  statValue: { fontSize: '22px', fontWeight: 700, color: '#00ff88' },
  detList: { maxHeight: 200, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 },
  detRow: {
    display: 'flex', justifyContent: 'space-between', padding: '6px 10px',
    background: '#12121c', borderRadius: 4, fontSize: '12px',
  },
  spinner: {
    width: 40, height: 40, border: '3px solid #1a1a2e',
    borderTop: '3px solid #00ff88', borderRadius: '50%',
    animation: 'spin 0.8s linear infinite',
  },
  videoNav: { display: 'flex', alignItems: 'center', gap: 12, justifyContent: 'center' },
  placeholder: { color: '#333', fontSize: '14px', textAlign: 'center' },
};

export default function App() {
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('yolov8x-pytorch');
  const [confidence, setConfidence] = useState(0.25);
  const [file, setFile] = useState(null);
  const [fileType, setFileType] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [videoFrameIdx, setVideoFrameIdx] = useState(0);
  const [connected, setConnected] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const fileRef = useRef(null);

  useEffect(() => {
    fetch(`${API_BASE}/v1/models`)
      .then(r => r.json())
      .then(data => { setModels(data.data.filter(m => m.available)); setConnected(true); })
      .catch(() => setConnected(false));
  }, []);

  const handleFile = useCallback((f) => {
    if (!f) return;
    const isVid = f.type.startsWith('video/');
    const isImg = f.type.startsWith('image/');
    if (!isVid && !isImg) return alert('Upload an image or video.');
    setFile(f); setFileType(isVid ? 'video' : 'image');
    setResult(null); setVideoFrameIdx(0);
    if (isImg) {
      const r = new FileReader();
      r.onload = (e) => setPreview(e.target.result);
      r.readAsDataURL(f);
    } else setPreview(URL.createObjectURL(f));
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault(); setIsDragging(false);
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  }, [handleFile]);

  const runDetection = async () => {
    if (!file || loading) return;
    setLoading(true); setResult(null);
    try {
      const fd = new FormData(); fd.append('file', file);
      const ep = fileType === 'video' ? 'video' : 'image';
      const params = new URLSearchParams({
        model: selectedModel, confidence: confidence.toString(),
        ...(fileType === 'video' ? { frame_interval: '5', max_frames: '60' } : {}),
      });
      const res = await fetch(`${API_BASE}/v1/detect/${ep}?${params}`, { method: 'POST', body: fd });
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      const data = await res.json();
      setResult(data); setVideoFrameIdx(0);
    } catch (err) { alert(`Detection failed: ${err.message}`); }
    finally { setLoading(false); }
  };

  const curFrame = result?.frames?.[videoFrameIdx];

  return (
    <div style={styles.app}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');
        * { margin: 0; padding: 0; box-sizing: border-box; }
        @keyframes spin { to { transform: rotate(360deg); } }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #0a0a0f; }
        ::-webkit-scrollbar-thumb { background: #2a2a3e; border-radius: 3px; }
        select option { background: #12121c; color: #e0e0e8; }
      `}</style>

      <header style={styles.header}>
        <div>
          <div style={styles.title}>&#9678; DETECT STUDIO</div>
          <div style={styles.subtitle}>Object Detection Inference Optimization</div>
        </div>
        <div style={styles.status}>
          <div style={styles.statusDot(connected)} />
          {connected ? 'API Connected' : 'Disconnected'}
        </div>
      </header>

      <div style={styles.main}>
        <aside style={styles.sidebar}>
          <div style={styles.section}>
            <div style={styles.sectionTitle}>Model</div>
            <select style={styles.select} value={selectedModel}
              onChange={e => setSelectedModel(e.target.value)}>
              {models.map(m => <option key={m.id} value={m.id}>{m.id} [{m.type}]</option>)}
            </select>
          </div>

          <div style={styles.section}>
            <div style={styles.sectionTitle}>Confidence threshold</div>
            <input type="range" min="0.05" max="0.95" step="0.05"
              value={confidence} onChange={e => setConfidence(+e.target.value)} style={styles.slider} />
            <div style={styles.sliderLabel}>
              <span>0.05</span>
              <span style={{ color: '#00ff88' }}>{confidence.toFixed(2)}</span>
              <span>0.95</span>
            </div>
          </div>

          <div style={styles.section}>
            <div style={styles.sectionTitle}>Upload</div>
            <div style={styles.dropzone(isDragging)}
              onClick={() => fileRef.current?.click()}
              onDragOver={e => { e.preventDefault(); setIsDragging(true); }}
              onDragLeave={() => setIsDragging(false)} onDrop={handleDrop}>
              <div style={styles.dropText}>
                {file
                  ? <><strong>{file.name}</strong><br />{(file.size / 1024 / 1024).toFixed(1)} MB</>
                  : <>Drop image or video<br />or click to browse</>}
              </div>
              <input ref={fileRef} type="file" accept="image/*,video/*"
                style={{ display: 'none' }} onChange={e => handleFile(e.target.files[0])} />
            </div>
          </div>

          <button style={styles.btn('primary', !file || loading || !connected)}
            onClick={runDetection} disabled={!file || loading || !connected}>
            {loading ? 'Running...' : 'Run Detection'}
          </button>

          {result && (
            <div style={styles.section}>
              <div style={styles.sectionTitle}>Detections</div>
              <div style={styles.detList}>
                {(fileType === 'image' ? result.detections : (curFrame?.detections || []))
                  .map((d, i) => (
                    <div key={i} style={styles.detRow}>
                      <span>{d.class_name}</span>
                      <span style={{ color: '#00ff88' }}>{(d.confidence * 100).toFixed(1)}%</span>
                    </div>
                  ))}
              </div>
            </div>
          )}
        </aside>

        <main style={styles.content}>
          {result && (
            <div style={styles.statsBar}>
              <div style={styles.stat}>
                <div style={styles.statLabel}>Latency</div>
                <div style={styles.statValue}>
                  {fileType === 'video'
                    ? `${result.avg_latency_ms?.toFixed(1)} ms`
                    : `${result.latency_ms?.toFixed(1)} ms`}
                </div>
              </div>
              <div style={styles.stat}>
                <div style={styles.statLabel}>Detections</div>
                <div style={styles.statValue}>
                  {fileType === 'video' ? curFrame?.num_detections ?? '-' : result.num_detections}
                </div>
              </div>
              <div style={styles.stat}>
                <div style={styles.statLabel}>Model</div>
                <div style={{ ...styles.statValue, fontSize: 14, color: '#e0e0e8' }}>{result.model}</div>
              </div>
              {fileType === 'video' && (
                <div style={styles.stat}>
                  <div style={styles.statLabel}>Effective FPS</div>
                  <div style={styles.statValue}>{result.effective_fps?.toFixed(1)}</div>
                </div>
              )}
            </div>
          )}

          <div style={styles.imgBox}>
            {loading ? (
              <div style={{ textAlign: 'center' }}>
                <div style={styles.spinner} />
                <div style={{ marginTop: 16, color: '#666', fontSize: 13 }}>Running {selectedModel}...</div>
              </div>
            ) : result ? (
              <img src={`data:image/jpeg;base64,${fileType === 'video' ? curFrame?.annotated_image : result.annotated_image}`}
                style={styles.img} alt="Detection result" />
            ) : preview ? (
              fileType === 'image'
                ? <img src={preview} style={styles.img} alt="Preview" />
                : <video src={preview} style={styles.img} controls muted />
            ) : (
              <div style={styles.placeholder}>Upload an image or video to get started</div>
            )}
          </div>

          {result?.frames && (
            <div style={styles.videoNav}>
              <button style={styles.btn('secondary', videoFrameIdx === 0)}
                onClick={() => setVideoFrameIdx(i => Math.max(0, i - 1))} disabled={videoFrameIdx === 0}>
                &#9664; Prev
              </button>
              <span style={{ fontSize: 13, color: '#888' }}>
                Frame {videoFrameIdx + 1} / {result.frames.length}
                {curFrame && ` (${curFrame.timestamp_s}s)`}
              </span>
              <button style={styles.btn('secondary', videoFrameIdx >= result.frames.length - 1)}
                onClick={() => setVideoFrameIdx(i => Math.min(result.frames.length - 1, i + 1))}
                disabled={videoFrameIdx >= result.frames.length - 1}>
                Next &#9654;
              </button>
              <input type="range" min={0} max={result.frames.length - 1} value={videoFrameIdx}
                onChange={e => setVideoFrameIdx(+e.target.value)} style={{ ...styles.slider, flex: 1 }} />
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
