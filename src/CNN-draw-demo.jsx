import React, { useRef, useEffect, useState } from "react";
import * as tf from "@tensorflow/tfjs";

console.log("TEST: file imported");

function CNNDrawDemo() {
  const canvasRef = useRef(null);
  const ctxRef = useRef(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [activations, setActivations] = useState([]);
  const [classifier, setClassifier] = useState(null);
  const [examples, setExamples] = useState([]); // {label, features}
  const [training, setTraining] = useState(false);
  const [status, setStatus] = useState("ready");

  function getKernels() {
    const v = [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1],
    ];
    const h = [
      [-1, -2, -1],
      [0, 0, 0],
      [1, 2, 1],
    ];
    const d1 = [
      [2, -1, -1],
      [-1, 2, -1],
      [-1, -1, 2],
    ];
    const d2 = [
      [-1, -1, 2],
      [-1, 2, -1],
      [2, -1, -1],
    ];
    const blob = [
      [0.0, -1.0, 0.0],
      [-1.0, 4.0, -1.0],
      [0.0, -1.0, 0.0],
    ];

    const kernels = [v, h, d1, d2, blob];
    const kh = 3,
      kw = 3,
      inC = 1,
      outC = kernels.length;
    const arr = new Float32Array(kh * kw * inC * outC);
    for (let k = 0; k < kernels.length; k++) {
      const kernel = kernels[k];
      for (let y = 0; y < kh; y++) {
        for (let x = 0; x < kw; x++) {
          const idx = y * kw * outC + x * outC + k;
          arr[idx] = kernel[y][x];
        }
      }
    }
    return tf.tensor4d(arr, [kh, kw, inC, outC]);
  }

  useEffect(() => {
    const canvas = canvasRef.current;
    canvas.width = 280;
    canvas.height = 280;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = 18;
    ctx.strokeStyle = "white";
    ctxRef.current = ctx;
  }, []);

  function startDrawing(e) {
    setIsDrawing(true);
    const rect = canvasRef.current.getBoundingClientRect();
    const x = (e.clientX || e.touches?.[0]?.clientX) - rect.left;
    const y = (e.clientY || e.touches?.[0]?.clientY) - rect.top;
    ctxRef.current.beginPath();
    ctxRef.current.moveTo(x, y);
  }

  function draw(e) {
    if (!isDrawing) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = (e.clientX || e.touches?.[0]?.clientX) - rect.left;
    const y = (e.clientY || e.touches?.[0]?.clientY) - rect.top;
    ctxRef.current.lineTo(x, y);
    ctxRef.current.stroke();
  }

  function stopDrawing() {
    setIsDrawing(false);
    try {
      ctxRef.current.closePath();
    } catch (e) {}
  }

  function clearCanvas() {
    const canvas = canvasRef.current;
    const ctx = ctxRef.current;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setPrediction(null);
    setActivations([]);
  }

  function getImageTensor() {
    const canvas = canvasRef.current;
    const off = document.createElement("canvas");
    off.width = 28;
    off.height = 28;
    const offCtx = off.getContext("2d");
    offCtx.drawImage(canvas, 0, 0, off.width, off.height);
    const imgData = offCtx.getImageData(0, 0, off.width, off.height).data;
    const arr = new Float32Array(28 * 28);
    let p = 0;
    for (let i = 0; i < imgData.length; i += 4) {
      const r = imgData[i];
      arr[p++] = (255 - r) / 255;
    }
    return tf.tensor4d(arr, [1, 28, 28, 1]);
  }

  async function runFilters() {
    setStatus("running filters");
    tf.engine().startScope();
    const img = getImageTensor();
    const kernels = getKernels();
    const conv = tf.conv2d(img, kernels, [1, 1], "same");
    const act = conv.relu();

    const acts = await act.array();
    const maps = [];
    const channels = acts[0][0][0].length || 5;
    for (let ch = 0; ch < channels; ch++) {
      const map = new Array(28 * 28);
      for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
          map[y * 28 + x] = acts[0][y][x][ch];
        }
      }
      maps.push({ w: 28, h: 28, data: map });
    }

    setActivations(maps);

    conv.dispose();
    act.dispose();
    kernels.dispose();
    img.dispose();
    tf.engine().endScope();
    setStatus("ready");
  }

  function drawActivationToCanvas(el, tile) {
    if (!el || !tile) return;
    const ctx = el.getContext("2d");
    const { w, h, data } = tile;
    const img = ctx.createImageData(w, h);
    let min = Infinity,
      max = -Infinity;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const range = max - min || 1;
    for (let i = 0; i < data.length; i++) {
      const v = Math.floor(((data[i] - min) / range) * 255);
      img.data[i * 4 + 0] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    off.getContext("2d").putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, el.width, el.height);
    ctx.drawImage(off, 0, 0, el.width, el.height);
  }

  async function extractFeaturesTensor() {
    const img = getImageTensor();
    const kernels = getKernels();
    const conv = tf.conv2d(img, kernels, [1, 1], "same");
    const act = conv.relu();
    const gap = act.mean([1, 2]);
    const feats = await gap.data();
    conv.dispose();
    act.dispose();
    gap.dispose();
    kernels.dispose();
    img.dispose();
    return Array.from(feats);
  }

  async function addExample(label) {
    setStatus(`adding example ${label}`);
    const feats = await extractFeaturesTensor();
    setExamples((s) => [...s, { label, features: feats }]);
    setStatus("ready");
  }

  async function trainClassifier() {
    if (examples.length === 0) return alert("no examples yet");
    setTraining(true);
    setStatus("training");

    const xs = tf.tensor2d(examples.map((e) => e.features));
    const labels = examples.map((e) => e.label);
    const uniqueLabels = Array.from(new Set(labels)).sort();
    const labelToIdx = {};
    uniqueLabels.forEach((l, i) => (labelToIdx[l] = i));
    const ys = tf.tensor2d(
      labels.map((l) => {
        const arr = new Array(uniqueLabels.length).fill(0);
        arr[labelToIdx[l]] = 1;
        return arr;
      })
    );

    const model = tf.sequential();
    model.add(
      tf.layers.dense({ inputShape: [xs.shape[1]], units: 16, activation: "relu" })
    );
    model.add(tf.layers.dense({ units: uniqueLabels.length, activation: "softmax" }));
    model.compile({ optimizer: tf.train.adam(0.01), loss: "categoricalCrossentropy", metrics: ["accuracy"] });

    await model.fit(xs, ys, { epochs: 30, batchSize: Math.min(16, examples.length), verbose: 0 });

    setClassifier({ model, labelToIdx, idxToLabel: uniqueLabels });

    xs.dispose();
    ys.dispose();
    setTraining(false);
    setStatus("trained");
    alert("trained classifier on your examples — try Predict");
  }

  async function predictWithClassifier() {
    if (!classifier) return alert("train classifier first (collect examples and train)");
    setStatus("predicting");
    const feats = await extractFeaturesTensor();
    const x = tf.tensor2d([feats]);
    const probs = classifier.model.predict(x);
    const data = await probs.data();
    const idx = data.indexOf(Math.max(...data));
    const label = classifier.idxToLabel[idx];
    setPrediction({ label, confidence: data[idx].toFixed(3), raw: Array.from(data) });
    x.dispose();
    probs.dispose && probs.dispose();
    setStatus("ready");
  }

  function resetDataset() {
    setExamples([]);
    if (classifier && classifier.model) classifier.model.dispose();
    setClassifier(null);
    setPrediction(null);
    setStatus("ready");
  }

  return (
    <div style={{ padding: 16, maxWidth: 1024, margin: "0 auto", fontFamily: "sans-serif" }}>
      <h1 style={{ fontSize: 20, marginBottom: 12 }}>Tiny built-in CNN demo — no external model</h1>

      <div style={{ display: "flex", gap: 16 }}>
        <div>
          <canvas
            ref={canvasRef}
            onMouseDown={startDrawing}
            onMouseMove={draw}
            onMouseUp={stopDrawing}
            onMouseLeave={stopDrawing}
            width={280}
            height={280}
            style={{ border: "1px solid #ccc", cursor: "crosshair", display: "block" }}
          />

          <div style={{ marginTop: 8, display: "flex", gap: 8 }}>
            <button onClick={clearCanvas}>Clear</button>
            <button onClick={runFilters}>Run filters</button>
            <button onClick={async () => { await extractFeaturesTensor(); alert("features extracted"); }}>
              Extract features
            </button>
          </div>

          <div style={{ marginTop: 12 }}>
            <div style={{ fontSize: 13, marginBottom: 6 }}>Label & add example (draw, then click a label). Collected: {examples.length}</div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {Array.from({ length: 10 }).map((_, i) => (
                <button key={i} onClick={() => addExample(String(i))} style={{ padding: "6px 8px" }}>{i}</button>
              ))}
            </div>

            <div style={{ marginTop: 10, display: "flex", gap: 8 }}>
              <button onClick={trainClassifier} disabled={training || examples.length === 0}>Train classifier</button>
              <button onClick={predictWithClassifier} disabled={!classifier}>Predict</button>
              <button onClick={resetDataset}>Reset</button>
            </div>
          </div>

          <div style={{ marginTop: 12 }}>
            <div style={{ fontWeight: 600 }}>Prediction</div>
            <div style={{ fontSize: 13 }}>
              {prediction ? `Label: ${prediction.label}  confidence: ${prediction.confidence}` : "No prediction yet"}
            </div>
            <div style={{ fontSize: 11, color: "#666", marginTop: 6 }}>Status: {status}</div>
          </div>
        </div>

        <div style={{ flex: 1 }}>
          <div style={{ marginBottom: 8 }}>
            <div style={{ fontWeight: 600 }}>Activation maps (handcrafted filters)</div>
            <div style={{ fontSize: 13 }}>Click "Run filters" to apply 5 built-in filters. Tiles show filter responses.</div>
          </div>

          <div style={{ overflow: "auto", maxHeight: 520 }}>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8 }}>
              {activations && activations.length > 0 ? (
                activations.map((tile, i) => (
                  <div key={i} style={{ textAlign: "center" }}>
                    <canvas width={112} height={112} ref={(el) => drawActivationToCanvas(el, { w: tile.w, h: tile.h, data: tile.data })} style={{ border: "1px solid #ddd", display: "block", marginBottom: 6 }} />
                    <div style={{ fontSize: 11 }}>Filter {i + 1}</div>
                  </div>
                ))
              ) : (
                <div style={{ fontSize: 13 }}>No activations yet. Draw something and click "Run filters"</div>
              )}
            </div>
          </div>
        </div>
      </div>

      <div style={{ marginTop: 16, fontSize: 13, color: "#333" }}>
        <strong>Notes</strong>
        <ul>
          <li>Add several examples per label for better classifier results</li>
          <li>All computation runs in the browser — no external model files needed</li>
        </ul>
      </div>
    </div>
  );
}

console.log("TEST: CNNDrawDemo is:", typeof CNNDrawDemo);

export default CNNDrawDemo;
