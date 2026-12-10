import React, { useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import { X, RefreshCw, Square } from 'lucide-react';
import { API_URL } from '../config';

// Friendly names for the background tasks
const TASK_LABELS = {
    train_seed_model: 'Seed training (YOLO)',
    train_main_model: 'Main training (YOLO)',
    train_seg_model: 'Segmentation training',
    train_ocr_model: 'OCR character training',
    train_crnn_model: 'OCR line (CRNN) training',
    train_value_model: 'OCR whole-word training',
    train_tesseract_model: 'OCR Tesseract training',
    auto_annotate_remaining: 'Auto annotate',
    curriculum_auto_annotate: 'Auto annotate (curriculum)',
    train_crop_cls_model: 'Classifier training',
};

const taskLabel = (name) => {
    const short = String(name || '?').split('.').pop();
    return TASK_LABELS[short] || short;
};

const shortTime = (iso) => (iso ? new Date(iso).toLocaleString() : '');

const cell = { padding: '6px 8px', borderBottom: '1px solid #eee', fontSize: 13, textAlign: 'left' };

/** The jobs the worker is running now, and the jobs waiting behind it. */
const JobsPanel = ({ onClose }) => {
    const [jobs, setJobs] = useState({ running: [], waiting: [], can_restart_worker: false });
    const [error, setError] = useState(null);
    const [message, setMessage] = useState(null);

    const load = useCallback(async () => {
        try {
            const res = await axios.get(`${API_URL}/queue/jobs`);
            setJobs(res.data);
            setError(null);
        } catch (e) {
            setError(e.response?.data?.detail || 'Could not read the job list.');
        }
    }, []);

    // refresh every 3 seconds while this window is open
    useEffect(() => {
        load();
        const timer = setInterval(load, 3000);
        return () => clearInterval(timer);
    }, [load]);

    const stopJob = async (job) => {
        if (!window.confirm(`Stop "${taskLabel(job.name)}"?`)) return;
        try {
            await axios.post(`${API_URL}/queue/jobs/${job.id}/stop`);
            setMessage('Stop sent. A running job stops at its next check. If it does not, use "Restart worker".');
            load();
        } catch (e) {
            setError(e.response?.data?.detail || 'Could not stop that job.');
        }
    };

    const restartWorker = async () => {
        if (!window.confirm('Restart the worker? The job that is running now is lost and has to be started again.')) return;
        try {
            await axios.post(`${API_URL}/queue/restart-worker`);
            setMessage('Worker restarted.');
            load();
        } catch (e) {
            setError(e.response?.data?.detail || 'Could not restart the worker.');
        }
    };

    const rows = (list, canStop) => list.map(job => (
        <tr key={job.id}>
            <td style={cell}><b>{taskLabel(job.name)}</b></td>
            <td style={cell}>{job.project_name || '—'}</td>
            <td style={cell}>{shortTime(job.created_at)}</td>
            <td style={{ ...cell, color: '#888', fontFamily: 'monospace' }}>{String(job.id).slice(0, 8)}</td>
            <td style={cell}>
                {canStop && (
                    <button onClick={() => stopJob(job)}
                        style={{ display: 'inline-flex', alignItems: 'center', gap: 4, padding: '3px 10px', border: 0,
                                 borderRadius: 6, background: '#dc143c', color: '#fff', cursor: 'pointer', fontSize: 12 }}>
                        <Square size={11} /> Stop
                    </button>
                )}
            </td>
        </tr>
    ));

    const table = (title, list, empty) => (
        <div style={{ marginBottom: 18 }}>
            <h4 style={{ margin: '0 0 6px' }}>{title} ({list.length})</h4>
            {list.length === 0 ? (
                <p style={{ color: '#888', margin: 0, fontSize: 13 }}>{empty}</p>
            ) : (
                <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                    <thead>
                        <tr>
                            {['Job', 'Project', 'Started', 'ID', ''].map(h => (
                                <th key={h} style={{ ...cell, color: '#888', fontWeight: 600 }}>{h}</th>
                            ))}
                        </tr>
                    </thead>
                    <tbody>{rows(list, true)}</tbody>
                </table>
            )}
        </div>
    );

    return (
        <div style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.5)', zIndex: 9000,
                      display: 'flex', alignItems: 'center', justifyContent: 'center' }}
            onClick={onClose}>
            <div style={{ background: '#fff', color: '#222', borderRadius: 12, width: 'min(760px, 94vw)',
                          maxHeight: '85vh', overflowY: 'auto', padding: 20 }}
                onClick={e => e.stopPropagation()}>
                <div style={{ display: 'flex', alignItems: 'center', marginBottom: 12 }}>
                    <h3 style={{ margin: 0, flex: 1 }}>Background jobs</h3>
                    <button onClick={load} title="Refresh" style={{ border: 0, background: 'none', cursor: 'pointer' }}>
                        <RefreshCw size={16} />
                    </button>
                    <button onClick={onClose} title="Close" style={{ border: 0, background: 'none', cursor: 'pointer' }}>
                        <X size={18} />
                    </button>
                </div>

                <p style={{ fontSize: 12, color: '#666', marginTop: 0 }}>
                    The worker runs one job at a time. A new job waits until the running one is finished.
                    If training seems stuck, look here first.
                </p>

                {error && <p style={{ color: '#c00', fontSize: 13 }}>{error}</p>}
                {message && <p style={{ color: '#080', fontSize: 13 }}>{message}</p>}

                {table('Running now', jobs.running, 'Nothing is running.')}
                {table('Waiting', jobs.waiting, 'Nothing is waiting.')}

                <div style={{ borderTop: '1px solid #eee', paddingTop: 12 }}>
                    {jobs.can_restart_worker ? (
                        <button onClick={restartWorker}
                            style={{ padding: '6px 14px', border: '1px solid #dc143c', borderRadius: 6,
                                     background: '#fff', color: '#dc143c', cursor: 'pointer', fontWeight: 600 }}>
                            Restart worker
                        </button>
                    ) : (
                        <span style={{ fontSize: 12, color: '#888' }}>
                            "Restart worker" is only available in the exe.
                        </span>
                    )}
                    <span style={{ fontSize: 12, color: '#888', marginLeft: 10 }}>
                        Use it when a job is stuck and Stop does nothing.
                    </span>
                </div>
            </div>
        </div>
    );
};

export default JobsPanel;
