import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import { Type, X, Download, Play, Square, RefreshCw, Check, AlertTriangle } from 'lucide-react';
import RegionClassPicker, { useRegionClasses, regionPayload } from './RegionClassPicker';
import './OcrTrainingPanel.css';

import { API_URL } from '../config';

const pct = (v) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);

/* Simple accuracy sparkline over epochs */
function AccSparkline({ history }) {
    const vals = (history || []).map(h => h.val_accuracy).filter(v => v != null);
    if (vals.length < 2) return null;
    const W = 260, H = 56;
    const min = Math.min(...vals), max = Math.max(...vals);
    const range = max - min || 0.01;
    const pts = vals.map((v, i) =>
        `${((i / (vals.length - 1)) * W).toFixed(1)},${(H - ((v - min) / range) * (H - 6) - 3).toFixed(1)}`
    ).join(' ');
    return (
        <svg width={W} height={H} className="ocr-sparkline">
            <polyline points={pts} fill="none" stroke="#4ade80" strokeWidth="2"
                strokeLinejoin="round" strokeLinecap="round" />
        </svg>
    );
}

/* Loss over epochs: one line for the training loss, one for the validation loss */
function LossSparkline({ history }) {
    const train = (history || []).map(h => h.loss);
    const val = (history || []).map(h => h.val_loss);
    const all = [...train, ...val].filter(v => v != null);
    if (all.length < 2) return null;
    const W = 260, H = 56;
    const min = Math.min(...all), max = Math.max(...all);
    const range = max - min || 0.01;
    // turn one list of numbers into the points of a line
    const toPoints = (list) => {
        const pts = [];
        list.forEach((v, i) => {
            if (v == null) return;
            const x = list.length > 1 ? (i / (list.length - 1)) * W : 0;
            const y = H - ((v - min) / range) * (H - 6) - 3;
            pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
        });
        return pts.join(' ');
    };
    return (
        <svg width={W} height={H} className="ocr-sparkline">
            <polyline points={toPoints(train)} fill="none" stroke="#f87171" strokeWidth="2"
                strokeLinejoin="round" strokeLinecap="round" />
            <polyline points={toPoints(val)} fill="none" stroke="#fbbf24" strokeWidth="2"
                strokeLinejoin="round" strokeLinecap="round" />
        </svg>
    );
}

const lossText = (v) => (v == null ? '—' : v.toFixed(4));

const OcrTrainingPanel = ({ project, onClose }) => {
    const [stats, setStats]       = useState(null);
    const [regionClasses, setRegionClasses] = useRegionClasses(stats?.all_class_counts);
    const [modelInfo, setModelInfo] = useState(null);
    const [error, setError]       = useState(null);

    // engine: 'cnn' (per-char classifier), 'tesseract' (fine-tuned traineddata),
    // 'crnn' (CTC line recognizer — reads a whole line at once), or 'seg'
    // (segment model's dot masks reconnected into glyphs, read by the cnn model)
    const [engine, setEngine]     = useState('cnn');
    const [ignoreClasses, setIgnoreClasses] = useState([]);   // classes left out of training
    const [levelWord, setLevelWord] = useState(false);       // whole word: turn each word level using its polygon
    const [balanceTilt, setBalanceTilt] = useState(false);   // whole word: same number of samples per tilt band for every word
    const [wordBoxCrops, setWordBoxCrops] = useState(false);   // whole word: train on the word box, not the whole region
    const [plainGray, setPlainGray] = useState(true);          // whole word: match the Android app's grayscale
    // Reading type: 'word' = whole-word classifier (value engine), 'char' = character engines
    const readingType = engine === 'value' ? 'word' : 'char';

    // training settings
    const [epochs, setEpochs]     = useState(50);
    const [maxIterations, setMaxIterations] = useState(800);
    const [crnnEpochs, setCrnnEpochs] = useState(40);
    // CRNN training always mixes in ~3000 lines built from EMNIST
    // handwritten-character images by default, covering every 0-9/A-Z
    // character even ones never labeled in this project -- useful for
    // general robustness, but it means the model can learn to read
    // characters that were never actually shown to it in a real labeled
    // box. On by default keeps behavior unchanged for existing projects;
    // switch it off per-run when a project's own labeled photos should be
    // the only source of truth for which characters actually exist.
    const [useEmnist, setUseEmnist] = useState(true);
    const [target, setTarget]     = useState(300);
    const [imgSize, setImgSize]   = useState(64);
    const [fineTune, setFineTune] = useState(false);
    const [usePretrained, setUsePretrained] = useState(true);
    const [focusChars, setFocusChars] = useState([]);

    // running job
    const [taskId, setTaskId]     = useState(null);
    const [testing, setTesting]   = useState(false);
    const [testResult, setTestResult] = useState(null);
    // Closed vocabulary for CRNN reads: when the plate can only say one of
    // a few known values (badge plates: 4, 6, 10, 11, ...), listing them
    // here makes the decoder score each candidate's exact CTC probability
    // and pick the best — a misread outside the list becomes impossible.
    const [allowedValues, setAllowedValues] = useState('');
    const [evaluating, setEvaluating] = useState(false);
    const [evalResult, setEvalResult] = useState(null);
    const [running, setRunning]   = useState(false);
    const [meta, setMeta]         = useState(null);   // live progress meta
    const [result, setResult]     = useState(null);   // final task result
    const pollRef = useRef(null);

    const loadStats = useCallback(() => {
        axios.get(`${API_URL}/ocr/dataset-stats/${project.id}`)
            .then(res => setStats(res.data))
            .catch(() => setError('Could not load character dataset stats.'));
        axios.get(`${API_URL}/ocr/model-status/${project.id}`)
            .then(res => setModelInfo(res.data))
            .catch(() => {});
    }, [project.id]);

    useEffect(() => { loadStats(); }, [loadStats]);
    useEffect(() => () => { if (pollRef.current) clearInterval(pollRef.current); }, []);

    const pollTask = useCallback((id) => {
        if (pollRef.current) clearInterval(pollRef.current);
        pollRef.current = setInterval(async () => {
            try {
                const res = await axios.get(`${API_URL}/pipeline/task-status/${id}`);
                const { status, meta: m, result: r, error: err } = res.data;
                if (status === 'STARTED' && m) setMeta(m);
                if (status === 'SUCCESS') {
                    clearInterval(pollRef.current);
                    setRunning(false);
                    if (r?.error) { setError(r.error); }
                    else {
                        setResult(r);
                        loadStats();
                    }
                    axios.patch(`${API_URL}/pipeline/jobs/${id}`, {
                        status: r?.error ? 'failure' : 'success',
                        result_meta: r || {},
                        finished_at: new Date().toISOString(),
                    }).catch(() => {});
                } else if (status === 'FAILURE' || status === 'REVOKED') {
                    clearInterval(pollRef.current);
                    setRunning(false);
                    setError(err || 'Training failed or was stopped.');
                    axios.patch(`${API_URL}/pipeline/jobs/${id}`, {
                        status: 'failure', finished_at: new Date().toISOString(),
                    }).catch(() => {});
                }
            } catch { /* transient — keep polling */ }
        }, 2000);
    }, [loadStats]);

    // A training run keeps going on the server after this panel is closed —
    // it's a Celery task, not tied to the browser tab. The panel always
    // OPENS on the "cnn" tab regardless of which engine you were actually
    // training, so checking only the current tab's job type here missed a
    // still-running crnn/tesseract job on open (looked blank/finished),
    // then "found" it the moment you switched tabs — reading as a brand
    // new training suddenly starting instead of the same run resuming
    // mid-way. Check every engine's jobs once and jump straight to
    // whichever one is actually running.
    useEffect(() => {
        const JOB_TYPE_TO_ENGINE = {
            ocr_crnn_training: 'crnn', ocr_tesseract_training: 'tesseract', ocr_training: 'cnn',
            ocr_value_training: 'value',
        };
        axios.get(`${API_URL}/pipeline/jobs/${project.id}`)
            .then(res => {
                const jobs = res.data || [];
                const active = jobs.find(j => (j.status === 'pending' || j.status === 'started')
                    && JOB_TYPE_TO_ENGINE[j.job_type]);
                if (active) {
                    setEngine(JOB_TYPE_TO_ENGINE[active.job_type]);
                    setTaskId(active.id);
                    setRunning(true);
                    pollTask(active.id);
                }
            })
            .catch(() => {});
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [project.id, pollTask]);

    const startTraining = async (hardImageIds) => {
        setError(null); setResult(null); setMeta(null);
        try {
            const res = engine === 'value'
                ? await axios.post(`${API_URL}/ocr/train-value/${project.id}`, {
                    epochs: crnnEpochs,
                    region_classes: regionPayload(regionClasses),
                    ignore_classes: ignoreClasses.length ? ignoreClasses : null,
                    plain_gray: plainGray,
                    word_box_crops: wordBoxCrops,
                    balance_tilt: wordBoxCrops && balanceTilt,
                    level_word: wordBoxCrops && levelWord,
                    ...(hardImageIds?.length ? { hard_image_ids: hardImageIds } : {}),
                })
                : engine === 'crnn'
                ? await axios.post(`${API_URL}/ocr/train-crnn/${project.id}`, {
                    epochs: crnnEpochs,
                    emnist_lines: useEmnist ? 3000 : 0,
                    region_classes: regionPayload(regionClasses),
                    ignore_classes: ignoreClasses.length ? ignoreClasses : null,
                    ...(hardImageIds?.length ? { hard_image_ids: hardImageIds } : {}),
                })
                : engine === 'tesseract'
                ? await axios.post(`${API_URL}/ocr/train-tesseract/${project.id}`, {
                    max_iterations: maxIterations,
                    ignore_classes: ignoreClasses.length ? ignoreClasses : null,
                })
                : await axios.post(`${API_URL}/ocr/train/${project.id}`, {
                    epochs: fineTune ? Math.min(epochs, 25) : epochs,
                    target_per_class: target,
                    region_classes: regionPayload(regionClasses),
                    ignore_classes: ignoreClasses.length ? ignoreClasses : null,
                    img_size: imgSize,
                    fine_tune: fineTune,
                    focus_classes: fineTune ? focusChars : [],
                    use_pretrained: usePretrained,
                });
            setTaskId(res.data.task_id);
            setRunning(true);
            axios.post(`${API_URL}/pipeline/jobs`, {
                task_id: res.data.task_id,
                project_id: project.id,
                job_type: engine === 'value' ? 'ocr_value_training'
                    : engine === 'crnn' ? 'ocr_crnn_training'
                    : engine === 'tesseract' ? 'ocr_tesseract_training' : 'ocr_training',
            }).catch(() => {});
            pollTask(res.data.task_id);
        } catch (e) {
            setError(e.response?.data?.detail || 'Could not start OCR training.');
        }
    };

    const stopTraining = () => {
        if (!taskId) return;
        axios.post(`${API_URL}/pipeline/cancel/${taskId}`).catch(() => {});
    };

    const handleTestImage = async (e) => {
        const f = e.target.files?.[0];
        e.target.value = ''; // allow re-selecting the same file
        if (!f) return;
        setTesting(true); setTestResult(null); setError(null);
        try {
            const form = new FormData();
            form.append('file', f);
            const lex = engine === 'crnn' && allowedValues.trim()
                ? `&allowed_values=${encodeURIComponent(allowedValues.trim())}` : '';
            const res = await axios.post(
                `${API_URL}/ocr/predict/${project.id}?engine=${engine}${lex}`, form, {
                headers: { 'Content-Type': 'multipart/form-data' },
            });
            setTestResult(res.data);
        } catch (err) {
            setError(err.response?.data?.detail || 'Prediction failed.');
        } finally {
            setTesting(false);
        }
    };

    const evaluateOnTrainingData = async () => {
        setEvaluating(true); setEvalResult(null); setError(null);
        try {
            const params = { engine };
            if (engine === 'crnn' && allowedValues.trim()) {
                params.allowed_values = allowedValues.trim();
            }
            const res = await axios.get(
                `${API_URL}/ocr/evaluate-on-training/${project.id}`, { params });
            setEvalResult(res.data);
        } catch (err) {
            setError(err.response?.data?.detail || 'Evaluation failed.');
        } finally {
            setEvaluating(false);
        }
    };

    const download = async (fileType, filename) => {
        try {
            const res = await axios.get(
                `${API_URL}/ocr/download/${project.id}/${fileType}`,
                { responseType: 'blob' }
            );
            const url = URL.createObjectURL(new Blob([res.data]));
            const link = document.createElement('a');
            link.href = url; link.download = filename;
            document.body.appendChild(link); link.click();
            document.body.removeChild(link);
            URL.revokeObjectURL(url);
        } catch {
            setError(`Failed to download ${filename}.`);
        }
    };

    const charCounts = stats?.char_counts || {};
    const chars = Object.keys(charCounts);
    const maxCount = Math.max(1, ...Object.values(charCounts));
    const history = meta?.history || result?.history || [];
    const finalMeta = result || modelInfo?.meta;

    return (
        <div className="ocr-overlay" onClick={e => { if (e.target === e.currentTarget) onClose(); }}>
            <div className="ocr-panel">
                <div className="ocr-header">
                    <div className="ocr-header-left">
                        <div className="ocr-header-icon"><Type size={20} /></div>
                        <div>
                            <h2>OCR Character Training</h2>
                            <p>{project.name} — train a character reader (.tflite) from your labeled boxes</p>
                        </div>
                    </div>
                    <div className="ocr-header-actions">
                        <button className="ocr-btn-icon" onClick={loadStats} title="Refresh"><RefreshCw size={15} /></button>
                        <button className="ocr-btn-icon" onClick={onClose}><X size={18} /></button>
                    </div>
                </div>

                <div className="ocr-body">
                    {error && (
                        <div className="ocr-error">
                            <AlertTriangle size={15} /> {error}
                            <button onClick={() => setError(null)}><X size={14} /></button>
                        </div>
                    )}

                    {/* ── Dataset overview ──────────────────────── */}
                    <div className="ocr-section">
                        <h3>Character dataset</h3>
                        {chars.length === 0 ? (
                            <p className="ocr-hint">
                                No single-character labels found yet. In the annotation workspace,
                                zoom into a plate photo, draw one box around each character and
                                label it with that character (e.g. <b>U</b>, <b>V</b>, <b>4</b>).
                                Each box becomes one training image automatically.
                            </p>
                        ) : (
                            <>
                                <p className="ocr-hint">
                                    {stats.total_chars} labeled characters, {chars.length} classes,
                                    from {stats.annotated_images} annotated photos.
                                    Under-represented characters are balanced by augmentation
                                    (rotation, lighting, blur, stroke thickness) up to {target}/class.
                                </p>
                                <div className="ocr-bars">
                                    {chars.map(c => (
                                        <div key={c} className="ocr-bar-col" title={`${c}: ${charCounts[c]}`}>
                                            <div className="ocr-bar-track">
                                                <div className="ocr-bar-fill"
                                                    style={{ height: `${(charCounts[c] / maxCount) * 100}%` }} />
                                            </div>
                                            <span className="ocr-bar-char">{c}</span>
                                            <span className="ocr-bar-count">{charCounts[c]}</span>
                                        </div>
                                    ))}
                                </div>
                            </>
                        )}
                    </div>

                    {/* ── Engine choice ─────────────────────────── */}
                    <div className="ocr-section">
                        <h3>Reading type</h3>
                        <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
                            <button type="button" disabled={running}
                                className={`ocr-engine-card ${readingType === 'char' ? 'selected' : ''}`}
                                style={{ cursor: 'pointer', flex: 1 }}
                                onClick={() => { if (engine === 'value') setEngine('cnn'); setResult(null); setTestResult(null); }}>
                                <b>Character by character</b>
                                <p>Reads each letter / digit (number plate, engine plate…).</p>
                            </button>
                            <button type="button" disabled={running}
                                className={`ocr-engine-card ${readingType === 'word' ? 'selected' : ''}`}
                                style={{ cursor: 'pointer', flex: 1 }}
                                onClick={() => { setEngine('value'); setResult(null); setTestResult(null); }}>
                                <b>Whole word</b>
                                <p>Picks one word for the whole box (fuel cap → petrol / diesel).</p>
                            </button>
                        </div>
                        <h3>OCR engine</h3>
                        <div className="ocr-engine-choice">
                            <label style={readingType === 'word' ? { display: 'none' } : undefined} className={`ocr-engine-card ${engine === 'cnn' ? 'selected' : ''}`}>
                                <input type="radio" name="ocr-engine" value="cnn"
                                    checked={engine === 'cnn'} disabled={running}
                                    onChange={() => { setEngine('cnn'); setResult(null); setTestResult(null); }} />
                                <div>
                                    <b>TensorFlow character model (.tflite)</b>
                                    <p title="Reads one character at a time from your labeled boxes. Pretrained on EMNIST + synthetic engraved characters. Runs on-device with tflite_flutter.">Reads one character at a time from your labeled boxes.</p>
                                </div>
                            </label>
                            <label style={readingType === 'word' ? { display: 'none' } : undefined} className={`ocr-engine-card ${engine === 'crnn' ? 'selected' : ''}`}>
                                <input type="radio" name="ocr-engine" value="crnn"
                                    checked={engine === 'crnn'} disabled={running}
                                    onChange={() => { setEngine('crnn'); setResult(null); setTestResult(null); }} />
                                <div>
                                    <b>CRNN line reader (.tflite) — recommended</b>
                                    <p title="A real OCR: reads a whole cropped line at once (YOLO gives the text area, this reads it). Knows all 0–9/A–Z out of the box and fine-tunes on your engraved font. Exports to TFLite for Flutter.">Reads a whole cropped line at once; fine-tunes on your font.</p>
                                </div>
                            </label>
                            <label style={readingType === 'char' ? { display: 'none' } : undefined} className={`ocr-engine-card ${engine === 'value' ? 'selected' : ''}`}>
                                <input type="radio" name="ocr-engine" value="value"
                                    checked={engine === 'value'} disabled={running}
                                    onChange={() => { setEngine('value'); setResult(null); setTestResult(null); }} />
                                <div>
                                    <b>Whole-word classifier (.tflite) — reads one word per box</b>
                                    <p title="Not character-by-character OCR: it looks at the whole cropped word and picks one of the words labeled in this project (for example Petrol or Diesel). Because it never reads letter by letter, it cannot drop or add a letter. The most robust choice when the box can only say a few known words and labeled photos are scarce.">Picks one of your labeled words (for example Petrol or Diesel) for the whole box.</p>
                                </div>
                            </label>
                            <label style={readingType === 'word' ? { display: 'none' } : undefined} className={`ocr-engine-card ${engine === 'tesseract' ? 'selected' : ''}`}>
                                <input type="radio" name="ocr-engine" value="tesseract"
                                    checked={engine === 'tesseract'} disabled={running}
                                    onChange={() => { setEngine('tesseract'); setResult(null); setTestResult(null); }} />
                                <div>
                                    <b>Tesseract fine-tune (.traineddata)</b>
                                    <p title="Starts from Google's pretrained eng model (tessdata_best) and fine-tunes it on your labeled boxes, grouped into text lines (the tesstrain flow). Drop-in file for flutter_tesseract_ocr.">Fine-tunes Google's Tesseract on your labeled lines.</p>
                                </div>
                            </label>
                            <label style={readingType === 'word' ? { display: 'none' } : undefined} className={`ocr-engine-card ${engine === 'seg' ? 'selected' : ''}`}>
                                <input type="radio" name="ocr-engine" value="seg"
                                    checked={engine === 'seg'} disabled={running}
                                    onChange={() => { setEngine('seg'); setResult(null); setTestResult(null); }} />
                                <div>
                                    <b>Segment dot-reconnect — for dotted/engraved characters</b>
                                    <p title="For dot-peen engraved plates where a character is a cluster of dots (a tilted 0 can read as 9/8/anything). Uses the trained segment model to get each character's own dot mask, closes the gaps between dots into one solid glyph, then reads it with this same character model. Train the segment model (with polygon masks) from the pipeline panel first.">Joins dot-peen dots into solid glyphs, then reads them.</p>
                                </div>
                            </label>
                        </div>
                    </div>

                    {/* ── Settings + start ──────────────────────── */}
                    <div className="ocr-section">
                        <h3>Training</h3>
                        {(engine === 'value' || engine === 'crnn' || engine === 'cnn') && (
                            <RegionClassPicker classCounts={stats?.all_class_counts}
                                selected={regionClasses} onChange={setRegionClasses}
                                ignored={ignoreClasses} onIgnoredChange={setIgnoreClasses} />
                        )}
                        {engine === 'crnn' ? (
                        <>
                        <div className="ocr-settings">
                            <label>Epochs
                                <input type="number" min="5" max="200" value={crnnEpochs}
                                    disabled={running}
                                    onChange={e => setCrnnEpochs(+e.target.value || 40)} />
                            </label>
                            <p className="ocr-hint" style={{ flexBasis: '100%' }}>
                                Trains on your real lines + thousands of lines composited from your
                                own character crops + synthetic text for full-alphabet knowledge.
                                First run is the slowest; exports <b>ocr_crnn.tflite</b> + <b>charset.txt</b>.
                            </p>
                        </div>
                        <div className="ocr-finetune">
                            <label className="ocr-finetune-toggle">
                                <input type="checkbox" checked={useEmnist} disabled={running}
                                    onChange={e => setUseEmnist(e.target.checked)} />
                                <span>
                                    <b>Include EMNIST handwritten samples</b> — extra real digits/letters for robustness. Turn off if a phantom extra character shows up in reads.
                                </span>
                            </label>
                        </div>
                        </>
                        ) : engine === 'value' ? (
                        <div className="ocr-settings">
                            <label>Epochs
                                <input type="number" min="5" max="200" value={crnnEpochs}
                                    disabled={running}
                                    onChange={e => setCrnnEpochs(+e.target.value || 40)} />
                            </label>
                            <p className="ocr-hint" style={{ flexBasis: '100%' }}>
                                Whole-word reading: the detector box (e.g. CAP) is cropped and
                                classified as one of the words drawn inside it (e.g. PETROL / DIESEL).
                                Do <b>not</b> tick those word classes under "Ignore" — ignore only
                                the classes you never want read (e.g. urea cap).
                                Exports <b>ocr_value.tflite</b> + <b>value_labels.txt</b>.
                            </p>
                            <label className="ocr-finetune-toggle" style={{ flexBasis: '100%' }}>
                                <input type="checkbox" checked={plainGray} disabled={running}
                                    onChange={e => setPlainGray(e.target.checked)} />
                                <span>
                                    <b>Match the Android app (plain grayscale)</b> — recommended when
                                    this model will run in a Flutter APK. Untick only to test in ai-vision.
                                </span>
                            </label>
                            <label className="ocr-finetune-toggle" style={{ flexBasis: '100%' }}>
                                <input type="checkbox" checked={wordBoxCrops} disabled={running}
                                    onChange={e => setWordBoxCrops(e.target.checked)} />
                                <span>
                                    <b>Train on the word box (cap → word)</b> — crops only the Petrol / Diesel box
                                    inside the cap, not the whole cap, and tilts it up to 25°. The app must then
                                    also find the word box and crop it before reading.
                                </span>
                            </label>
                            <label className="ocr-finetune-toggle" style={{ flexBasis: '100%', opacity: wordBoxCrops ? 1 : 0.5 }}>
                                <input type="checkbox" checked={wordBoxCrops && levelWord} disabled={running || !wordBoxCrops}
                                    onChange={e => setLevelWord(e.target.checked)} />
                                <span>
                                    <b>Level the word (use the polygon)</b> — turns every word level using the polygon you
                                    drew around it, so the model never sees the tilt. It also trains upside-down copies.
                                    The words must be drawn as polygons (a plain box has no tilt to remove and is used
                                    as it is). Reading must level the word the same way: ai-vision's test box does it
                                    for you; the phone app needs the matching change.
                                </span>
                            </label>
                            <label className="ocr-finetune-toggle" style={{ flexBasis: '100%', opacity: wordBoxCrops ? 1 : 0.5 }}>
                                <input type="checkbox" checked={wordBoxCrops && balanceTilt} disabled={running || !wordBoxCrops}
                                    onChange={e => setBalanceTilt(e.target.checked)} />
                                <span>
                                    <b>Balance the tilt</b> — measures how much each word is tilted and gives every word the
                                    same number of training samples in every tilt band, so the model cannot learn the tilt
                                    instead of the letters. Needs "Train on the word box". Works together with "Level the word":
                                    then it balances the tilt that is left (levelled words count as level, photos that could
                                    not be levelled keep their own tilt). The tilt check below is shown
                                    after every training that uses the word box, ticked or not.
                                </span>
                            </label>
                        </div>
                        ) : engine === 'tesseract' ? (
                        <div className="ocr-settings">
                            <label>Max iterations
                                <input type="number" min="100" max="10000" step="100"
                                    value={maxIterations} disabled={running}
                                    onChange={e => setMaxIterations(+e.target.value || 800)} />
                            </label>
                        </div>
                        ) : (<>
                        <div className="ocr-settings">
                            <label>Epochs
                                <input type="number" min="5" max="300" value={epochs}
                                    disabled={running}
                                    onChange={e => setEpochs(+e.target.value || 50)} />
                            </label>
                            <label>Samples per class (after augmentation)
                                <input type="number" min="50" max="5000" step="50" value={target}
                                    disabled={running}
                                    onChange={e => setTarget(+e.target.value || 300)} />
                            </label>
                            <label>Character image size
                                <select value={imgSize} disabled={running}
                                    onChange={e => setImgSize(+e.target.value)}>
                                    <option value={48}>48 × 48</option>
                                    <option value={64}>64 × 64 (recommended)</option>
                                    <option value={96}>96 × 96</option>
                                </select>
                            </label>
                        </div>

                        {!fineTune && (
                            <div className="ocr-finetune">
                                <label className="ocr-finetune-toggle">
                                    <input type="checkbox" checked={usePretrained} disabled={running}
                                        onChange={e => setUsePretrained(e.target.checked)} />
                                    <span>
                                        <b>Head start with character knowledge (recommended)</b> — pre-learns 0–9/A–Z from EMNIST first (one-time ~0.5 GB download).
                                    </span>
                                </label>
                            </div>
                        )}

                        {modelInfo?.has_model && (
                            <div className="ocr-finetune">
                                <label className="ocr-finetune-toggle">
                                    <input type="checkbox" checked={fineTune} disabled={running}
                                        onChange={e => {
                                            setFineTune(e.target.checked);
                                            if (e.target.checked && focusChars.length === 0 && modelInfo?.meta?.per_class_accuracy) {
                                                // Pre-select characters below 95% from the last run
                                                setFocusChars(Object.entries(modelInfo.meta.per_class_accuracy)
                                                    .filter(([, a]) => a < 0.95).map(([c]) => c));
                                            }
                                        }} />
                                    <span>
                                        <b>Fine-tune existing model</b> — continue from the trained model
                                        (faster, keeps its knowledge) and push harder on weak characters
                                    </span>
                                </label>
                                {fineTune && (
                                    <>
                                        <p className="ocr-hint">
                                            Focus characters (click to toggle) — these get ~2.5× more
                                            training samples. The rest still train normally, so nothing is forgotten:
                                        </p>
                                        <div className="ocr-focus-chips">
                                            {(modelInfo?.meta?.classes || chars).map(c => {
                                                const acc = modelInfo?.meta?.per_class_accuracy?.[c];
                                                const on = focusChars.includes(c);
                                                return (
                                                    <button key={c}
                                                        className={`ocr-chip ocr-chip--toggle ${on ? 'selected' : ''}`}
                                                        disabled={running}
                                                        title={acc != null ? `last accuracy ${pct(acc)}` : ''}
                                                        onClick={() => setFocusChars(prev =>
                                                            on ? prev.filter(x => x !== c) : [...prev, c])}>
                                                        {c}{acc != null && acc < 0.95 ? '!' : ''}
                                                    </button>
                                                );
                                            })}
                                        </div>
                                    </>
                                )}
                            </div>
                        )}
                        </>)}

                        {!running ? (
                            <button className="ocr-btn-train" onClick={() => startTraining()}
                                disabled={chars.length < 2}>
                                <Play size={15} /> {engine === 'tesseract'
                                    ? 'Fine-tune Tesseract (eng → engraved)'
                                    : engine === 'value' ? 'Train whole-word model'
                                    : fineTune ? 'Fine-tune model' : 'Train character model'}
                            </button>
                        ) : (
                            <div className="ocr-progress">
                                <div className="ocr-progress-row">
                                    <span className="ocr-spinner" />
                                    <span>
                                        {meta?.phase === 'building_lines' &&
                                            `Building text lines… ${meta.current}/${meta.total} photos (${meta.real_lines ?? 0} lines)`}
                                        {meta?.phase === 'synthesizing' && (meta.detail || 'Synthesizing training lines…')}
                                        {meta?.phase === 'training' && meta?.engine === 'crnn' &&
                                            `Training CRNN — epoch ${meta.epoch ?? 0}/${meta.total_epochs}` +
                                            (meta.eta_seconds ? ` (~${Math.ceil(meta.eta_seconds / 60)} min left)` : '')}
                                        {meta?.phase === 'extracting_lines' &&
                                            `Building text lines… ${meta.current}/${meta.total} photos (${meta.lines ?? 0} lines)`}
                                        {meta?.phase === 'preparing' && (meta.detail || 'Preparing…')}
                                        {(meta?.phase === 'preparing_train_lines' || meta?.phase === 'preparing_eval_lines') &&
                                            `Preparing Tesseract training files… ${meta.current}/${meta.total}`}
                                        {meta?.phase === 'evaluating' && 'Evaluating on held-out lines…'}
                                        {meta?.phase === 'training' && meta?.engine === 'tesseract' &&
                                            `Fine-tuning Tesseract — iteration ${meta.iteration ?? 0}/${meta.total_iterations}` +
                                            (meta.char_error != null ? ` (char error ${meta.char_error}%)` : '')}
                                        {meta?.phase === 'extracting_characters' &&
                                            `Cutting characters… ${meta.current}/${meta.total} photos`}
                                        {meta?.phase === 'building_lines' &&
                                            `Cutting the labeled boxes out of your photos… ${meta.current ?? 0}/${meta.total ?? '?'} photos (${meta.line_crops ?? 0} crops)`}
                                        {meta?.phase === 'augmenting' && meta?.engine === 'value' &&
                                            'Making extra training copies of each crop (a few minutes)…'}
                                        {meta?.phase === 'augmenting' && meta?.engine !== 'value' && 'Balancing classes with augmentation…'}
                                        {meta?.phase === 'pretraining' &&
                                            `Building pre-trained base (one-time): ${meta.detail || ''}` +
                                            (meta.epoch ? ` — epoch ${meta.epoch}/${meta.total_epochs}` :
                                             meta.current ? ` ${meta.current}/${meta.total}` : '')}
                                        {meta?.phase === 'evaluating' && 'Evaluating on held-out lines…'}
                                        {(!meta || (meta?.phase === 'training' && meta?.engine !== 'tesseract' && meta?.engine !== 'crnn')) &&
                                            `Training — epoch ${meta?.epoch ?? 0}/${meta?.total_epochs ?? epochs}` +
                                            (meta?.batch && meta?.total_batches
                                                ? `, batch ${meta.batch}/${meta.total_batches}` : '') +
                                            (meta?.eta_seconds ? ` (~${Math.ceil(meta.eta_seconds / 60)} min left)` : '')}
                                    </span>
                                    <button className="ocr-btn-stop" onClick={stopTraining}>
                                        <Square size={13} /> Stop
                                    </button>
                                </div>
                                {history.some(h => h.val_accuracy != null) && (
                                    <div className="ocr-live">
                                        <AccSparkline history={history} />
                                        <span>val accuracy: {pct(history[history.length - 1]?.val_accuracy)}</span>
                                    </div>
                                )}
                                {history.some(h => h.loss != null || h.val_loss != null) && (
                                    <div className="ocr-live">
                                        <LossSparkline history={history} />
                                        <span>
                                            <b style={{ color: '#f87171' }}>●</b> train loss: {lossText(history[history.length - 1]?.loss)}
                                            {'  '}
                                            <b style={{ color: '#fbbf24' }}>●</b> val loss: {lossText(history[history.length - 1]?.val_loss)}
                                        </span>
                                    </div>
                                )}
                            </div>
                        )}
                    </div>

                    {/* ── Results / trained model ───────────────── */}
                    {(engine === 'cnn' || engine === 'seg') && (result || modelInfo?.has_model) && (
                        <div className="ocr-section">
                            <h3>
                                {result ? <><Check size={15} className="ocr-ok" /> Training complete</> : 'Trained model'}
                            </h3>
                            {finalMeta && (
                                <div className="ocr-results">
                                    <div className="ocr-result-big">
                                        <span>{pct(finalMeta.val_accuracy)}</span>
                                        <small>validation accuracy</small>
                                    </div>
                                    <details className="ocr-details-dropdown">
                                        <summary>Training details</summary>
                                        {finalMeta.per_class_accuracy && (
                                            <div className="ocr-perclass">
                                                {Object.entries(finalMeta.per_class_accuracy).map(([c, a]) => (
                                                    <span key={c}
                                                        className={`ocr-chip ${a >= 0.95 ? 'ok' : a >= 0.8 ? 'warn' : 'bad'}`}>
                                                        {c} {pct(a)}
                                                    </span>
                                                ))}
                                            </div>
                                        )}
                                        {result?.started_from === 'pretrained_base' && (
                                            <p className="ocr-hint">
                                                {result?.base_info?.emnist_used
                                                    ? `Base knowledge: EMNIST (${result.base_info.emnist_samples} real characters) + ${result.base_info.synthetic_samples} synthetic.`
                                                    : 'Base knowledge: synthetic characters only — EMNIST was NOT downloaded (check server internet).'}
                                            </p>
                                        )}
                                        {result?.top_confusions?.length > 0 && (
                                            <p className="ocr-hint">
                                                Most confused: {result.top_confusions.slice(0, 5)
                                                    .map(t => `${t.pair.replace('->', ' → ')} (${t.count})`).join(', ')}.
                                                Label more examples of these characters and retrain.
                                            </p>
                                        )}
                                    </details>
                                </div>
                            )}
                            <div className="ocr-downloads">
                                <button onClick={() => download('tflite', 'ocr_model.tflite')}>
                                    <Download size={14} /> ocr_model.tflite
                                </button>
                                <button onClick={() => download('labels', 'labels.txt')}>
                                    <Download size={14} /> labels.txt
                                </button>
                                <button onClick={() => download('meta', 'ocr_meta.json')}>
                                    <Download size={14} /> ocr_meta.json
                                </button>
                            </div>
                            {/* ── Test window ─────────────────── */}
                            <div className="ocr-test">
                                <h3>Test the model</h3>
                                <p className="ocr-hint">
                                    Upload a plate photo — the characters are found and read with your
                                    trained model. For an honest test, use a photo the model was
                                    NOT trained on.
                                </p>
                                <label className={`ocr-btn-test ${testing ? 'busy' : ''}`}>
                                    {testing
                                        ? <><span className="ocr-spinner" /> Reading…</>
                                        : <>📷 Choose test image</>}
                                    <input type="file" accept="image/*" hidden
                                        disabled={testing} onChange={handleTestImage} />
                                </label>
                                {testResult && (
                                    <div className="ocr-test-result">
                                        <div className="ocr-test-text">
                                            <small>
                                                Model read ({testResult.num_found} characters)
                                                {testResult.detector === 'yolo-seg'
                                                    ? ' — dots reconnected from your trained segment model:'
                                                    : testResult.detector === 'yolo'
                                                    ? ' — boxes found by your trained YOLO detector:'
                                                    : ' — boxes found by basic image processing (train YOLO on this project for far better detection):'}
                                            </small>
                                            <span>{testResult.text}</span>
                                        </div>
                                        {testResult.preview && (
                                            <img className="ocr-test-preview" src={testResult.preview}
                                                alt="detected characters" />
                                        )}
                                        <div className="ocr-perclass">
                                            {testResult.characters.map((c, i) => (
                                                <span key={i}
                                                    className={`ocr-chip ${c.confidence >= 0.8 ? 'ok' : c.confidence >= 0.5 ? 'warn' : 'bad'}`}>
                                                    {c.char} {(c.confidence * 100).toFixed(0)}%
                                                </span>
                                            ))}
                                        </div>
                                        <p className="ocr-hint">
                                            Green = confident, yellow = unsure, red = probably wrong.
                                            Wrong characters? Label more examples of them and retrain/fine-tune.
                                        </p>
                                    </div>
                                )}
                            </div>

                            <p className="ocr-hint">
                                Bundle <b>ocr_model.tflite</b> + <b>labels.txt</b> into the Digi OCR app
                                (tflite_flutter). Input: one grayscale character crop, resized to
                                {` ${finalMeta?.img_size || imgSize}×${finalMeta?.img_size || imgSize}`}, values scaled to 0–1.
                            </p>
                        </div>
                    )}

                    {/* ── Tesseract results / trained model ─────── */}
                    {engine === 'tesseract' && (result?.engine === 'tesseract' || modelInfo?.tesseract?.has_model) && (
                        <div className="ocr-section">
                            <h3>
                                {result?.engine === 'tesseract'
                                    ? <><Check size={15} className="ocr-ok" /> Fine-tuning complete</>
                                    : 'Fine-tuned Tesseract model'}
                            </h3>
                            {(() => {
                                const tm = result?.engine === 'tesseract' ? result : modelInfo?.tesseract?.meta;
                                if (!tm) return null;
                                return (
                                    <div className="ocr-results">
                                        <div className="ocr-result-big">
                                            <span>{pct(tm.val_accuracy)}</span>
                                            <small>character accuracy on held-out lines
                                                ({tm.val_lines} lines; trained on {tm.train_lines})</small>
                                        </div>
                                        <details className="ocr-details-dropdown">
                                            <summary>Training details</summary>
                                            {tm.top_confusions?.length > 0 && (
                                                <p className="ocr-hint">
                                                    Most confused: {tm.top_confusions.slice(0, 5)
                                                        .map(t => `${t.pair.replace('->', ' → ')} (${t.count})`).join(', ')}.
                                                    Label more examples of these characters and retrain.
                                                </p>
                                            )}
                                            {(tm.eval_lines || []).slice(0, 8).map((l, i) => (
                                                <p key={i} className="ocr-hint" style={{ margin: '2px 0' }}>
                                                    <b>{l.truth}</b> → read as <b>{l.predicted || '(nothing)'}</b>
                                                    {l.truth === l.predicted ? ' ✓' : ''}
                                                </p>
                                            ))}
                                        </details>
                                    </div>
                                );
                            })()}
                            <div className="ocr-downloads">
                                <button onClick={() => download('traineddata', 'engraved.traineddata')}>
                                    <Download size={14} /> engraved.traineddata
                                </button>
                                <button onClick={() => download('tess_meta', 'tess_meta.json')}>
                                    <Download size={14} /> tess_meta.json
                                </button>
                            </div>
                            {/* ── Test window ─────────────────── */}
                            <div className="ocr-test">
                                <h3>Test the model</h3>
                                <p className="ocr-hint">
                                    Upload a plate photo — text lines are found and read with the
                                    fine-tuned Tesseract model. Use a photo it was NOT trained on.
                                </p>
                                <label className={`ocr-btn-test ${testing ? 'busy' : ''}`}>
                                    {testing
                                        ? <><span className="ocr-spinner" /> Reading…</>
                                        : <>📷 Choose test image</>}
                                    <input type="file" accept="image/*" hidden
                                        disabled={testing} onChange={handleTestImage} />
                                </label>
                                {testResult && (
                                    <div className="ocr-test-result">
                                        <div className="ocr-test-text">
                                            <small>Model read:</small>
                                            <span>{testResult.text || '(nothing)'}</span>
                                        </div>
                                        {testResult.preview && (
                                            <img className="ocr-test-preview" src={testResult.preview}
                                                alt="detected text lines" />
                                        )}
                                    </div>
                                )}
                            </div>
                            <p className="ocr-hint">
                                Bundle <b>engraved.traineddata</b> into the Digi OCR app with the
                                flutter_tesseract_ocr plugin (place it in the app's tessdata folder
                                and use language code <b>engraved</b>).
                            </p>
                        </div>
                    )}

                    {/* ── CRNN results / trained model ──────────── */}
                    {engine === 'value' && (result?.engine === 'value' || modelInfo?.value?.has_model) && (() => {
                        const vm = result?.engine === 'value' ? result : modelInfo?.value?.meta;
                        const perClass = vm?.per_class_accuracy || {};
                        return (
                            <div className="ocr-section">
                                <h3>{result?.engine === 'value'
                                    ? <><Check size={15} className="ocr-ok" /> Whole-word training complete</>
                                    : 'Trained whole-word model'}</h3>
                                <p className="ocr-hint">
                                    Words it can read: <b>{(vm?.classes || []).join(', ') || '—'}</b>
                                    {vm?.val_accuracy != null && <> · checked while training: <b>{pct(vm.val_accuracy)}</b> (the training stopped by this score, so it can look too good)</>}
                                </p>
                                {vm?.test_accuracy != null ? (
                                    <p className="ocr-hint">
                                        <b>Final test on {vm.test_photos} photos the model never saw: {pct(vm.test_accuracy)}</b>
                                        {vm.per_class_test_accuracy && <> — {Object.entries(vm.per_class_test_accuracy).map(([w, a]) => `${w}: ${pct(a)}`).join('  ·  ')}</>}
                                        {(vm.test_confusions || []).length > 0 && <> · mistakes: {vm.test_confusions.map(c => `${c.pair} ×${c.count}`).join(', ')}</>}
                                    </p>
                                ) : vm?.val_accuracy != null && (
                                    <p className="ocr-hint">No final test: there are too few photos per word to keep some aside (about 50 are needed for each word).</p>
                                )}
                                {Object.keys(perClass).length > 0 && (
                                    <p className="ocr-hint">
                                        {Object.entries(perClass).map(([w, a]) => `${w}: ${pct(a)}`).join('  ·  ')}
                                    </p>
                                )}
                                {(modelInfo?.value?.runs || []).length > 0 && (
                                    <div className="ocr-hint">
                                        <b>Training history</b> ({modelInfo.value.runs.length} trainings, newest first)
                                        <table style={{ width: '100%', fontSize: 12, marginTop: 4 }}>
                                            <thead><tr><th align="left">#</th><th align="left">When</th><th align="left">Final test</th><th align="left">Per word</th><th align="left">Options</th><th align="left">Mistakes</th></tr></thead>
                                            <tbody>
                                                {[...modelInfo.value.runs].reverse().map(r => (
                                                    <tr key={r.run}>
                                                        <td>{r.run}</td>
                                                        <td>{r.trained_at}</td>
                                                        <td>{r.test_accuracy != null ? `${pct(r.test_accuracy)} (${r.test_photos} photos)` : 'no test'}</td>
                                                        <td>{Object.entries(r.per_class_test_accuracy || {}).map(([w, a]) => `${w}: ${pct(a)}`).join(' · ') || '—'}</td>
                                                        <td>{[r.options?.word_box_crops && 'word box', r.options?.level_word && 'level', r.options?.balance_tilt && 'balance tilt'].filter(Boolean).join(', ') || '—'}</td>
                                                        <td>{(r.test_confusions || []).map(c => `${c.pair} ×${c.count}`).join(', ') || '—'}</td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                )}
                                {vm?.val_split && (
                                    <p className="ocr-hint">
                                        Held-out photos were picked as <b>{vm.val_split}</b>
                                        {vm.val_split.startsWith('blocks') ? ' (near-identical neighbouring photos stay on the same side, so this score is honest)' : ' (neighbouring photos may be on both sides, so this score can look better than it is)'}.
                                    </p>
                                )}
                                {vm?.level_word && (
                                    <p className="ocr-hint">
                                        <b>Words levelled with their polygon:</b> {vm.level_info?.leveled ?? 0} photos.
                                        {(vm.level_info?.leveled_auto ?? 0) > 0 && <div>· <b>{vm.level_info.leveled_auto}</b> more photos levelled with the tilt estimated from the picture (no usable polygon), the same way the reader does it</div>}
                                        {[['no_polygon', 'drawn as a plain box (no polygon)'],
                                          ['polygon_is_box', 'converted to a polygon but still the straight box (corners not moved onto the word)'],
                                          ['polygon_no_direction', 'polygon almost square (no long side)'],
                                          ['too_steep', 'tilted more than 60° (these get turned 90° first when read)'],
                                          ['odd_shape', 'polygon shape did not fit a straight word'],
                                          ['other', 'other reason']]
                                            .filter(([k]) => (vm.level_info?.[k] ?? 0) > 0)
                                            .map(([k, label]) => <div key={k}>· {vm.level_info[k]} photos not levelled, {label}: used as they are</div>)}
                                    </p>
                                )}
                                {vm?.tilt_report && (
                                    <div className="ocr-hint" style={{ marginTop: 8 }}>
                                        <b>Tilt check</b> (degrees, estimated from the picture; photos per tilt band){vm.balance_tilt ? ' · balanced for training' : ''}
                                        <table style={{ borderCollapse: 'collapse', marginTop: 6, fontSize: 12 }}>
                                            <thead>
                                                <tr>
                                                    <th style={{ textAlign: 'left', paddingRight: 10 }}>Word</th>
                                                    {vm.tilt_report.bands.map(b => <th key={b} style={{ padding: '0 6px', fontWeight: 500 }}>{b}</th>)}
                                                    <th style={{ padding: '0 6px', fontWeight: 500 }}>average</th>
                                                </tr>
                                            </thead>
                                            <tbody>
                                                {Object.entries(vm.tilt_report.counts).map(([word, row]) => (
                                                    <tr key={word}>
                                                        <td style={{ paddingRight: 10, fontWeight: 700 }}>{word}</td>
                                                        {row.map((n, i) => <td key={i} style={{ textAlign: 'center', padding: '0 6px' }}>{n || '·'}</td>)}
                                                        <td style={{ textAlign: 'center', padding: '0 6px' }}>{vm.tilt_report.mean[word] ?? '—'}</td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                        {vm.tilt_report.warning
                                            ? <div style={{ color: '#b45309', marginTop: 6, fontWeight: 600 }}>{vm.tilt_report.warning}</div>
                                            : <div style={{ marginTop: 6 }}>The tilt is spread about the same for every word.</div>}
                                        {vm.tilt_report.estimate_error_degrees != null && (
                                            <div style={{ marginTop: 6 }}>
                                                The tilt guessed from the picture alone, compared with your polygons ({vm.tilt_report.estimate_checked} words):
                                                off by <b>{vm.tilt_report.estimate_median_degrees}°</b> in the middle (median), <b>{vm.tilt_report.estimate_error_degrees}°</b> on average.
                                                Within 5°: <b>{vm.tilt_report.estimate_within_5_pct}%</b> · within 10°: <b>{vm.tilt_report.estimate_within_10_pct}%</b> · within 20°: <b>{vm.tilt_report.estimate_within_20_pct}%</b>.
                                                The phone can level the word by itself only if almost all are within 5-10°.
                                            </div>
                                        )}
                                    </div>
                                )}
                                <div className="ocr-downloads">
                                    <button onClick={() => download('value_tflite', 'ocr_value.tflite')}>
                                        <Download size={14} /> ocr_value.tflite
                                    </button>
                                    <button onClick={() => download('value_labels', 'value_labels.txt')}>
                                        <Download size={14} /> value_labels.txt
                                    </button>
                                    <button onClick={() => download('value_meta', 'value_meta.json')}>
                                        <Download size={14} /> value_meta.json
                                    </button>
                                </div>
                            </div>
                        );
                    })()}
                    {engine === 'value' && (
                        <div className="ocr-section">
                            <h3>Whole-word classifier — test</h3>
                            <div className="ocr-test">
                                <p className="ocr-hint">
                                    Classifies the located word into one of this project's labeled
                                    words. Train it first (button above), then test here. Use photos
                                    that were NOT used in training (other caps, other days), or the
                                    result will look better than it really is.
                                </p>
                                <label className={`ocr-btn-test ${testing ? 'busy' : ''}`}>
                                    {testing
                                        ? <><span className="ocr-spinner" /> Reading…</>
                                        : <>📷 Choose test image</>}
                                    <input type="file" accept="image/*" hidden
                                        disabled={testing} onChange={handleTestImage} />
                                </label>
                                {testResult && (
                                    <div className="ocr-test-result">
                                        <div className="ocr-test-text">
                                            <small>Classified value:</small>
                                            <span>{testResult.text || '(nothing)'}</span>
                                        </div>
                                        {testResult.characters?.[0]?.input_preview && (
                                            <div style={{ margin: '6px 0' }}>
                                                <small className="ocr-hint">What the model saw (32×256, enlarged ×4):</small><br />
                                                <img src={testResult.characters[0].input_preview} alt="model input"
                                                    style={{ maxWidth: '100%', border: '1px solid #444', background: '#fff' }} />
                                            </div>
                                        )}
                                        {testResult.characters?.[0]?.top_values && (
                                            <small className="ocr-hint">
                                                {testResult.characters[0].top_values.map(t =>
                                                    `${t.value}: ${(t.prob * 100).toFixed(1)}%`).join('  ·  ')}
                                            </small>
                                        )}
                                        {testResult.preview && (
                                            <img className="ocr-test-preview" src={testResult.preview}
                                                alt="classified line" />
                                        )}
                                    </div>
                                )}
                                <button className={`ocr-btn-test ${evaluating ? 'busy' : ''}`}
                                    onClick={evaluateOnTrainingData} disabled={evaluating}>
                                    {evaluating
                                        ? <><span className="ocr-spinner" /> Evaluating…</>
                                        : <>▶ Test on training data</>}
                                </button>
                                {evalResult && (
                                    <div className="ocr-test-result">
                                        <div className="ocr-test-text">
                                            <small>{evalResult.correct}/{evalResult.total} images exact match</small>
                                            <span>{pct(evalResult.accuracy)}</span>
                                        </div>
                                        {evalResult.results.some(r => !r.correct) && (
                                            <button className="ocr-btn-test" disabled={running}
                                                onClick={() => startTraining(
                                                    evalResult.results.filter(r => !r.correct).map(r => r.image_id))}>
                                                ↻ Retrain focused on {evalResult.results.filter(r => !r.correct).length} failures
                                            </button>
                                        )}
                                        <div className="ocr-eval-list">
                                            {evalResult.results.map(r => (
                                                <div key={r.image_id}
                                                    className={`ocr-eval-row ${r.correct ? 'ok' : 'bad'}`}>
                                                    <span className="ocr-eval-status">{r.correct ? '✓' : '✗'}</span>
                                                    <span className="ocr-eval-file">{r.filename}</span>
                                                    <span className="ocr-eval-truth">{r.truth}</span>
                                                    {!r.correct && (
                                                        <span className="ocr-eval-pred">→ {r.predicted || '(nothing)'}</span>
                                                    )}
                                                </div>
                                            ))}
                                        </div>
                                    </div>
                                )}
                            </div>
                        </div>
                    )}

                    {engine === 'crnn' && (result?.engine === 'crnn' || modelInfo?.crnn?.has_model) && (
                        <div className="ocr-section">
                            <h3>
                                {result?.engine === 'crnn'
                                    ? <><Check size={15} className="ocr-ok" /> Training complete</>
                                    : 'Trained CRNN line reader'}
                            </h3>
                            {(() => {
                                const cm = result?.engine === 'crnn' ? result : modelInfo?.crnn?.meta;
                                if (!cm) return null;
                                return (
                                    <div className="ocr-results">
                                        <div className="ocr-result-big">
                                            <span>{pct(cm.line_accuracy)}</span>
                                            <small>whole-line accuracy — {pct(cm.char_accuracy)} per character
                                                (held-out lines)</small>
                                        </div>
                                        <details className="ocr-details-dropdown">
                                            <summary>Training details</summary>
                                            {cm.labeled_chars && (
                                                <p className="ocr-hint">
                                                    Trained-on characters: {cm.labeled_chars.join(' ')}.
                                                    Others are known from synthetic text only — label real
                                                    examples of them to improve.
                                                </p>
                                            )}
                                            {cm.top_confusions?.length > 0 && (
                                                <p className="ocr-hint">
                                                    Most confused: {cm.top_confusions.slice(0, 5)
                                                        .map(t => `${t.pair.replace('->', ' → ')} (${t.count})`).join(', ')}.
                                                </p>
                                            )}
                                            {(cm.samples || []).slice(0, 8).map((l, i) => (
                                                <p key={i} className="ocr-hint" style={{ margin: '2px 0' }}>
                                                    <b>{l.truth}</b> → read as <b>{l.predicted || '(nothing)'}</b>
                                                    {l.truth === l.predicted ? ' ✓' : ''}
                                                </p>
                                            ))}
                                        </details>
                                    </div>
                                );
                            })()}
                            <div className="ocr-downloads">
                                <button onClick={() => download('crnn_tflite', 'ocr_crnn.tflite')}>
                                    <Download size={14} /> ocr_crnn.tflite
                                </button>
                                <button onClick={() => download('crnn_charset', 'charset.txt')}>
                                    <Download size={14} /> charset.txt
                                </button>
                                <button onClick={() => download('crnn_meta', 'crnn_meta.json')}>
                                    <Download size={14} /> crnn_meta.json
                                </button>
                            </div>
                            <div className="ocr-test">
                                <h3>Test the model</h3>
                                <p className="ocr-hint">
                                    Upload a plate photo — YOLO locates the text area(s) and the CRNN
                                    reads each line. Use a photo it was NOT trained on.
                                </p>
                                <label className="ocr-hint" style={{ display: 'block', marginBottom: 8 }}>
                                    Known values (optional, comma-separated — e.g.{' '}
                                    <b>4, 6, 10, 11, 44, 66</b>). When set, the reader picks the
                                    best-matching value from this list instead of guessing character
                                    by character — misreads outside the list become impossible.
                                    Applies to both tests below.
                                    <input type="text" value={allowedValues}
                                        placeholder="4, 6, 10, 11"
                                        style={{ display: 'block', width: '100%', marginTop: 4 }}
                                        onChange={e => setAllowedValues(e.target.value)} />
                                </label>
                                <label className={`ocr-btn-test ${testing ? 'busy' : ''}`}>
                                    {testing
                                        ? <><span className="ocr-spinner" /> Reading…</>
                                        : <>📷 Choose test image</>}
                                    <input type="file" accept="image/*" hidden
                                        disabled={testing} onChange={handleTestImage} />
                                </label>
                                {testResult && (
                                    <div className="ocr-test-result">
                                        <div className="ocr-test-text">
                                            <small>Model read
                                                {testResult.region_source === 'yolo_chars'
                                                    ? ' (YOLO-located character boxes):'
                                                    : testResult.region_source === 'yolo_plate'
                                                        ? ' (YOLO-located plate region):'
                                                        : testResult.detector === 'yolo'
                                                            ? ' (YOLO-located lines):'
                                                            : ' (whole frame — train YOLO for line detection):'}
                                            </small>
                                            <span>{testResult.text || '(nothing)'}</span>
                                        </div>
                                        {testResult.preview && (
                                            <img className="ocr-test-preview" src={testResult.preview}
                                                alt="detected text lines" />
                                        )}
                                    </div>
                                )}
                            </div>
                            <div className="ocr-test">
                                <h3>Test on training data</h3>
                                <p className="ocr-hint">
                                    Runs the model against every already-annotated image in this
                                    project and compares to the ground truth built from your own
                                    character boxes — no need to test one photo at a time or retype
                                    the correct answer, it's already labeled.
                                </p>
                                <button className={`ocr-btn-test ${evaluating ? 'busy' : ''}`}
                                    onClick={evaluateOnTrainingData} disabled={evaluating}>
                                    {evaluating
                                        ? <><span className="ocr-spinner" /> Evaluating…</>
                                        : <>▶ Test on training data</>}
                                </button>
                                {evalResult && (
                                    <div className="ocr-test-result">
                                        <div className="ocr-test-text">
                                            <small>{evalResult.correct}/{evalResult.total} images exact match</small>
                                            <span>{pct(evalResult.accuracy)}</span>
                                        </div>
                                        {evalResult.results.some(r => !r.correct) && (
                                            <button
                                                className="ocr-btn-test"
                                                disabled={running}
                                                title="Retrains with extra copies of exactly the photos above that
                                                    still failed, so the model gets more practice on them
                                                    specifically instead of the same amount as every other photo"
                                                onClick={() => startTraining(
                                                    evalResult.results.filter(r => !r.correct).map(r => r.image_id))}
                                            >
                                                ↻ Retrain focused on {evalResult.results.filter(r => !r.correct).length} failures
                                            </button>
                                        )}
                                        <div className="ocr-eval-list">
                                            {evalResult.results.map(r => (
                                                <div key={r.image_id}
                                                    className={`ocr-eval-row ${r.correct ? 'ok' : 'bad'}`}>
                                                    <span className="ocr-eval-status">{r.correct ? '✓' : '✗'}</span>
                                                    <span className="ocr-eval-file">{r.filename}</span>
                                                    <span className="ocr-eval-truth">{r.truth}</span>
                                                    {!r.correct && (
                                                        <span className="ocr-eval-pred">→ {r.predicted || '(nothing)'}</span>
                                                    )}
                                                </div>
                                            ))}
                                        </div>
                                    </div>
                                )}
                            </div>
                            <p className="ocr-hint">
                                Bundle <b>ocr_crnn.tflite</b> + <b>charset.txt</b> into the Digi OCR app.
                                Input: grayscale line crop 32×256, /255; output: per-timestep character
                                probabilities decoded with greedy CTC in Dart.
                            </p>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
};

export default OcrTrainingPanel;
