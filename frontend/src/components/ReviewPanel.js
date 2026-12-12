import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import { Stage, Layer, Rect, Line, Text, Image as KonvaImg, Group } from 'react-konva';
import useImage from 'use-image';
import './ReviewPanel.css';
import { Check, X, Sparkles, ChevronLeft, ChevronRight, ZoomIn, ZoomOut, Maximize2, Trash2, Square, PenTool, Scissors } from 'lucide-react';
import logoImg from '../logo.png';

import { API_URL, BASE_URL } from '../config';

const CanvasImage = ({ src, onLoad }) => {
    // No crossOrigin — see the same note in AnnotationWorkspace/SequencePanel:
    // this canvas never reads pixels back, and requesting CORS makes any
    // photo already cached from a plain <img> fail to load at all.
    const [img] = useImage(src);
    useEffect(() => {
        if (img && onLoad) {
            onLoad(img.naturalWidth || img.width, img.naturalHeight || img.height);
        }
    }, [img, onLoad]);
    return <KonvaImg image={img} />;
};

const ClassPicker = ({ classes, onConfirm, onCancel }) => {
    const [custom, setCustom] = useState('');
    const inputRef = useRef(null);

    // Focus the box so the user can start typing straight away
    useEffect(() => {
        if (inputRef.current) inputRef.current.focus();
    }, []);

    const typed = custom.trim().toLowerCase();
    const shown = classes.filter(c => c.toLowerCase().includes(typed));

    // Enter: exact name or first match if there is one, otherwise a new class
    const handleEnter = () => {
        if (!custom.trim()) return;
        const exact = classes.find(c => c.toLowerCase() === typed);
        if (exact) onConfirm(exact);
        else if (shown.length > 0) onConfirm(shown[0]);
        else onConfirm(custom.trim());
    };

    return (
        <div className="rp-class-overlay" onClick={onCancel}>
            <div className="rp-class-picker" onClick={e => e.stopPropagation()}>
                <div className="rp-class-header">
                    <span>Select Class</span>
                    <button onClick={onCancel}><X size={14} /></button>
                </div>
                <div className="rp-class-custom">
                    <input
                        ref={inputRef}
                        value={custom}
                        onChange={e => setCustom(e.target.value)}
                        placeholder="Search, or type a new class…"
                        onKeyDown={e => {
                            if (e.key === 'Enter') handleEnter();
                            if (e.key === 'Escape') onCancel();
                        }}
                    />
                    <button onClick={() => custom.trim() && onConfirm(custom.trim())}
                        title="Add the typed text as a new class">Add</button>
                </div>
                {classes.length > 0 && (
                    <div className="rp-class-list rp-class-list--chips">
                        {shown.map((cls, i) => (
                            <button key={cls}
                                className={`rp-class-item ${i === 0 && typed ? 'rp-class-item--first' : ''}`}
                                onClick={() => onConfirm(cls)}>
                                {cls}
                            </button>
                        ))}
                        {typed && shown.length === 0 && (
                            <span className="rp-class-nomatch">No match — Enter adds "{custom.trim()}" as a new class</span>
                        )}
                    </div>
                )}
            </div>
        </div>
    );
};

const PAGE_LOAD_BUST = Date.now();   // see AnnotationWorkspace: skip pre-rotation cached copies

export default function ReviewPanel({ project, images, onClose, onAnnotationsUpdated, filterImageIds, filterLabel, filterClassName }) {
    // Opened from LabelsPanel's "edit images" action — lets the user switch
    // which class they're targeting without leaving the panel, instead of
    // being locked to the one class they clicked in first.
    const isClassEditMode = filterClassName != null;

    // Local copies so switching class inside the panel doesn't need the parent.
    const [activeClassName, setActiveClassName] = useState(filterClassName || null);
    const [activeImageIds, setActiveImageIds] = useState(filterImageIds || null);
    const [classCounts, setClassCounts] = useState({});
    const [switchingClass, setSwitchingClass] = useState(false);

    // If filterImageIds is provided (e.g. from AL suggestions or class-edit mode),
    // show only those images. Otherwise show the normal annotated/annotating queue.
    // "Auto only" (default in the plain review queue): just the images that still
    // hold machine-made boxes. The id list is a snapshot taken when the panel opens
    // or the toggle is switched on, so images don't vanish while you verify them.
    const plainQueue = !(activeImageIds?.size > 0) && !isClassEditMode;
    const [autoOnly, setAutoOnly] = useState(true);
    const [autoIds, setAutoIds] = useState(null);   // Set<string> | null while loading
    const loadAutoIds = useCallback(() => {
        axios.get(`${API_URL}/projects/${project.id}/auto-annotated-images`)
            .then(res => {
                const ids = (res.data.image_ids || []).map(String);
                setAutoIds(new Set(ids));
                if (ids.length === 0) setAutoOnly(false);   // nothing machine-made to verify: show every frame
            })
            .catch(() => { setAutoIds(null); setAutoOnly(false); });
    }, [project.id]);
    useEffect(() => { if (plainQueue && autoOnly) loadAutoIds(); }, [plainQueue, autoOnly, loadAutoIds]);

    const [deletedImageIds, setDeletedImageIds] = useState(new Set());   // removed in this panel (parent list refreshes later)
    const reviewImagesAll = activeImageIds?.size > 0
        ? images.filter(img => activeImageIds.has(String(img.id)))
        : (plainQueue && autoOnly && autoIds)
            ? images.filter(img => autoIds.has(String(img.id)))
            : plainQueue
                ? images                       // every frame of the project, annotated or not
                : images.filter(img => img.status === 'annotated' || img.status === 'annotating');
    const reviewImages = deletedImageIds.size ? reviewImagesAll.filter(img => !deletedImageIds.has(img.id)) : reviewImagesAll;

    const [currentIdx, setCurrentIdx] = useState(0);
    const [annotations, setAnnotations] = useState([]);
    const [loading, setLoading] = useState(false);
    // Track which image IDs the user has explicitly acted on
    const [reviewedIds, setReviewedIds] = useState(new Set());
    const [canvasSize, setCanvasSize] = useState({ w: 700, h: 480 });
    const [isDrawing, setIsDrawing] = useState(false);
    const [newAnnotation, setNewAnnotation] = useState(null);
    const [pendingAnnotation, setPendingAnnotation] = useState(null);
    const [drawMode, setDrawMode] = useState('box'); // 'box' | 'polyline' | 'segment'
    const [newPolylinePoints, setNewPolylinePoints] = useState([]); // [{x,y}, ...] while drawing
    const [polylineCursor, setPolylineCursor] = useState(null);
    const [pendingPolyline, setPendingPolyline] = useState(null); // finished points, awaiting class
    const [pendingShapeType, setPendingShapeType] = useState(null); // 'polygon' | 'segment'
    const [statusMsg, setStatusMsg] = useState(null);
    // Actual displayed dimensions after EXIF orientation is applied by the browser
    const [loadedImageSize, setLoadedImageSize] = useState(null);
    // Zoom / pan
    const [userZoom, setUserZoom] = useState(1);
    const [stagePos, setStagePos] = useState({ x: 0, y: 0 });
    // Cache of { auto, total } annotation counts per image id (built as user browses)
    const [annCountCache, setAnnCountCache] = useState({});
    // Checked annotation ids on the current image — for "delete just these" selection
    const [selectedIds, setSelectedIds] = useState(new Set());
    const stageWrapRef = useRef(null);

    const currentImage = reviewImages[currentIdx] || null;

    // Declared early so zoom/draw handlers can reference them without TDZ
    const imgW = loadedImageSize?.width  || currentImage?.width  || 1;
    const imgH = loadedImageSize?.height || currentImage?.height || 1;
    const scale = currentImage ? Math.min(1, canvasSize.w / imgW, canvasSize.h / imgH) : 1;
    const stageW = currentImage ? Math.round(imgW * scale) : canvasSize.w;
    const stageH = currentImage ? Math.round(imgH * scale) : canvasSize.h;

    // Flash a short status message
    const showStatus = useCallback((msg) => {
        setStatusMsg(msg);
        setTimeout(() => setStatusMsg(null), 1800);
    }, []);

    // Annotation counts per class — powers the class dropdown so you can see
    // which classes actually have boxes before switching to them.
    const loadClassCounts = useCallback(() => {
        axios.get(`${API_URL}/projects/${project.id}/class-stats`)
            .then(res => setClassCounts(res.data))
            .catch(() => {});
    }, [project.id]);

    useEffect(() => {
        if (isClassEditMode) loadClassCounts();
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    // Switch which class this edit session targets — refetches that class's
    // images and points the delete button at it, without closing the panel.
    const handleClassSwitch = useCallback(async (newClassName) => {
        if (!newClassName || newClassName === activeClassName || switchingClass) return;
        setSwitchingClass(true);
        try {
            const res = await axios.get(
                `${API_URL}/projects/${project.id}/class-images/${encodeURIComponent(newClassName)}`
            );
            const idSet = new Set((res.data.image_ids || []).map(String));
            setActiveClassName(newClassName);
            setActiveImageIds(idSet);
            setCurrentIdx(0);
            setSelectedIds(new Set());
            showStatus(idSet.size
                ? `Now editing "${newClassName}" — ${idSet.size} image${idSet.size !== 1 ? 's' : ''}`
                : `No images use "${newClassName}" yet`);
        } catch {
            showStatus('Failed to load images for that class');
        } finally {
            setSwitchingClass(false);
        }
    }, [activeClassName, switchingClass, project.id, showStatus]);

    // Measure the rp-stage-wrap container directly to avoid image cropping
    // rp-stage-wrap has padding: 12px on all sides, so subtract 24px each axis
    const measureCanvas = useCallback(() => {
        if (stageWrapRef.current) {
            const r = stageWrapRef.current.getBoundingClientRect();
            if (r.width > 0 && r.height > 0) {
                setCanvasSize({ w: Math.max(200, r.width - 24), h: Math.max(150, r.height - 24) });
            }
        }
    }, []);

    useEffect(() => {
        measureCanvas();
        window.addEventListener('resize', measureCanvas);
        return () => window.removeEventListener('resize', measureCanvas);
    }, [measureCanvas]);

    // Re-measure when image changes so stageWrapRef is populated
    useEffect(() => {
        measureCanvas();
    }, [currentImage?.id, measureCanvas]);

    const handleImageLoad = useCallback((w, h) => {
        setLoadedImageSize({ width: w, height: h });
    }, []);

    // Reset loaded size, zoom, and pan when navigating to a different image
    useEffect(() => {
        setLoadedImageSize(null);
        setUserZoom(1);
        setStagePos({ x: 0, y: 0 });
        setPendingAnnotation(null);
        setNewAnnotation(null);
        setIsDrawing(false);
        setSelectedIds(new Set());
    }, [currentImage?.id]);

    // Load annotations when current image changes
    useEffect(() => {
        if (!currentImage) return;
        setLoading(true);
        setAnnotations([]);
        axios.get(`${API_URL}/annotations/image/${currentImage.id}`)
            .then(res => setAnnotations(res.data))
            .catch(() => setAnnotations([]))
            .finally(() => setLoading(false));
    }, [currentImage?.id]); // eslint-disable-line

    // Update per-image annotation count cache whenever annotations change
    useEffect(() => {
        if (!currentImage) return;
        const auto = annotations.filter(a => a.source !== 'manual').length;
        setAnnCountCache(prev => ({ ...prev, [currentImage.id]: { auto, total: annotations.length } }));
    }, [annotations, currentImage?.id]); // eslint-disable-line

    const navigate = useCallback((dir) => {
        setCurrentIdx(prev => {
            const next = prev + dir;
            if (next >= 0 && next < reviewImages.length) {
                setPendingAnnotation(null);
                setNewAnnotation(null);
                return next;
            }
            return prev;
        });
    }, [reviewImages.length]);

    const markReviewed = useCallback(() => {
        if (currentImage) {
            setReviewedIds(prev => new Set([...prev, currentImage.id]));
        }
    }, [currentImage]);

    const handleAcceptAnnotation = async (annId) => {
        try {
            await axios.patch(`${API_URL}/annotations/${annId}/verify`);
            setAnnotations(prev => prev.map(a => a.id === annId ? { ...a, source: 'manual' } : a));
            markReviewed();
        } catch {
            // silent
        }
    };

    const handleRejectAnnotation = async (annId) => {
        try {
            await axios.delete(`${API_URL}/annotations/${annId}`);
            setAnnotations(prev => prev.filter(a => a.id !== annId));
            markReviewed();
        } catch {
            // silent
        }
    };

    const handleAcceptAll = useCallback(async () => {
        const toVerify = annotations.filter(a => a.source !== 'manual');
        if (!toVerify.length) return;
        try {
            await Promise.all(toVerify.map(a => axios.patch(`${API_URL}/annotations/${a.id}/verify`)));
            setAnnotations(prev => prev.map(a => ({ ...a, source: 'manual' })));
            markReviewed();
            showStatus(`✓ Accepted ${toVerify.length} annotation${toVerify.length !== 1 ? 's' : ''}`);
        } catch {
            // silent
        }
    }, [annotations, markReviewed, showStatus]);

    const handleRejectAll = useCallback(async () => {
        const toDelete = annotations.filter(a => a.source !== 'manual');
        if (!toDelete.length) return;
        try {
            // One request: per-box deletes raced and left the image 'annotated' with no boxes.
            await axios.delete(`${API_URL}/annotations/image/${currentImage.id}/auto`);
            setAnnotations(prev => prev.filter(a => a.source === 'manual'));
            markReviewed();
            showStatus(`✕ Removed ${toDelete.length} auto annotation${toDelete.length !== 1 ? 's' : ''}`);
        } catch {
            // silent
        }
    }, [annotations, currentImage, markReviewed, showStatus]);

    const toggleSelected = useCallback((annId) => {
        setSelectedIds(prev => {
            const next = new Set(prev);
            if (next.has(annId)) next.delete(annId); else next.add(annId);
            return next;
        });
    }, []);

    const toggleSelectAll = useCallback(() => {
        setSelectedIds(prev =>
            prev.size === annotations.length ? new Set() : new Set(annotations.map(a => a.id))
        );
    }, [annotations]);

    const handleDeleteSelected = useCallback(async () => {
        if (selectedIds.size === 0) return;
        if (!window.confirm(`Delete the ${selectedIds.size} checked annotation(s) on this image? This cannot be undone.`)) return;
        try {
            await Promise.all([...selectedIds].map(id => axios.delete(`${API_URL}/annotations/${id}`)));
            setAnnotations(prev => prev.filter(a => !selectedIds.has(a.id)));
            setSelectedIds(new Set());
            markReviewed();
            showStatus(`✕ Deleted ${selectedIds.size} checked annotation(s)`);
        } catch {
            showStatus('Failed to delete selected annotations');
        }
    }, [selectedIds, markReviewed, showStatus]);

    const handleDeleteAllAnnotations = useCallback(async () => {
        if (!annotations.length) return;
        if (!window.confirm(`Delete all ${annotations.length} annotation(s) on this image? This cannot be undone.`)) return;
        try {
            await axios.post(`${API_URL}/images/${currentImage.id}/wipe`);     // one request: per-box deletes raced
            setAnnotations([]);
            markReviewed();
            showStatus('All annotations deleted');
            onAnnotationsUpdated?.();
        } catch {
            // silent
        }
    }, [annotations, currentImage, markReviewed, showStatus, onAnnotationsUpdated]);

    // One key / click: wipe every annotation (verified or not) on this image in a single request.
    const handleWipeImage = useCallback(async () => {
        if (!currentImage || !annotations.length) return;
        try {
            await axios.post(`${API_URL}/images/${currentImage.id}/wipe`);
            setAnnotations([]); setSelectedIds(new Set());
            markReviewed();
            showStatus('All annotations deleted (image back to pending)');
            onAnnotationsUpdated?.();
        } catch {
            showStatus('Failed to delete annotations');
        }
    }, [currentImage, annotations.length, markReviewed, showStatus, onAnnotationsUpdated]);

    // One key / click: delete the whole image (file + annotations). Asks once per open panel.
    const askedDeleteImage = useRef(false);
    const handleDeleteImage = useCallback(async () => {
        if (!currentImage) return;
        if (!askedDeleteImage.current) {
            if (!window.confirm(`Delete this image "${currentImage.filename}" with its ${annotations.length} annotation(s)?\n\nThis cannot be undone. You will not be asked again while this review window stays open.`)) return;
            askedDeleteImage.current = true;
        }
        try {
            await axios.delete(`${API_URL}/images/${currentImage.id}`);
            setDeletedImageIds(prev => new Set([...prev, currentImage.id]));
            setAnnotations([]); setSelectedIds(new Set());
            showStatus(`✕ Image deleted: ${currentImage.filename}`);
            onAnnotationsUpdated?.();
        } catch {
            showStatus('Failed to delete image');
        }
    }, [currentImage, annotations.length, showStatus, onAnnotationsUpdated]);

    useEffect(() => {      // after a delete the next image slides into this index; keep it in range
        if (reviewImages.length > 0 && currentIdx >= reviewImages.length) setCurrentIdx(reviewImages.length - 1);
    }, [reviewImages.length, currentIdx]);

    const handleDeleteAllProjectAnnotations = useCallback(async () => {
        if (!window.confirm(
            `Delete ALL annotations across every image in "${project.name}"?\n\nThis will reset all ${reviewImages.length} images back to unannotated. This cannot be undone.`
        )) return;
        try {
            const res = await axios.delete(`${API_URL}/projects/${project.id}/annotations`);
            setAnnotations([]);
            onAnnotationsUpdated?.();
            showStatus(`✕ Deleted ${res.data.deleted} annotations across all images`);
        } catch {
            showStatus('Failed to delete annotations');
        }
    }, [project, reviewImages.length, onAnnotationsUpdated, showStatus]);

    // Bulk-remove just the boxes of the filtered class across every image in
    // this edit-mode view. Other classes' boxes on the same images are kept —
    // clears the way to redraw fresh boxes for this class (or a renamed one).
    const handleDeleteClassAnnotations = useCallback(async () => {
        if (!activeClassName) return;
        if (!window.confirm(
            `Delete every "${activeClassName}" box across all ${reviewImages.length} image(s) shown here?\n\nOther boxes on these images are kept. This cannot be undone.`
        )) return;
        try {
            const res = await axios.delete(
                `${API_URL}/projects/${project.id}/class-annotations/${encodeURIComponent(activeClassName)}`
            );
            setAnnotations(prev => prev.filter(a => a.class_name !== activeClassName));
            setAnnCountCache({});
            loadClassCounts();
            onAnnotationsUpdated?.();
            showStatus(`✕ Deleted ${res.data.deleted_count} "${activeClassName}" box(es)`);
        } catch {
            showStatus('Failed to delete annotations');
        }
    }, [activeClassName, project, reviewImages.length, onAnnotationsUpdated, showStatus, loadClassCounts]);

    const finishPolyline = useCallback(() => {
        if (newPolylinePoints.length < 3) {
            setNewPolylinePoints([]);
            setPolylineCursor(null);
            return;
        }
        setPendingPolyline(newPolylinePoints);
        setPendingShapeType(drawMode === 'segment' ? 'segment' : 'polygon');
        setNewPolylinePoints([]);
        setPolylineCursor(null);
    }, [newPolylinePoints, drawMode]);

    const cancelPolyline = useCallback(() => {
        setNewPolylinePoints([]);
        setPolylineCursor(null);
    }, []);

    // Keyboard shortcuts
    useEffect(() => {
        const handler = (e) => {
            if (pendingAnnotation || pendingPolyline) return;
            // Only skip when the user is really typing. A checkbox / button / select that was just
            // clicked keeps focus, and used to swallow the arrow keys until the page was refreshed.
            const el = document.activeElement;
            const tag = el?.tagName;
            const typing = tag === 'TEXTAREA' || el?.isContentEditable ||
                (tag === 'INPUT' && !['checkbox', 'radio', 'button', 'submit', 'range', 'color'].includes(el.type));
            if (typing) return;
            if (el && el !== document.body && (tag === 'SELECT' || (tag === 'INPUT' && el.type === 'range')) &&
                (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) el.blur();   // let the arrows move images, not the control

            if ((drawMode === 'polyline' || drawMode === 'segment') && newPolylinePoints.length > 0) {
                if (e.key === 'Enter') { e.preventDefault(); finishPolyline(); return; }
                if (e.key === 'Escape') { e.preventDefault(); cancelPolyline(); return; }
            }

            if (e.key === 'ArrowRight') { e.preventDefault(); navigate(1); }
            if (e.key === 'ArrowLeft')  { e.preventDefault(); navigate(-1); }
            if (e.key === 'e' || e.key === 'E') handleAcceptAll();
            if (e.key === 'r' || e.key === 'R') handleRejectAll();
            if (e.key === 'd' || e.key === 'D') handleWipeImage();
            if (e.key === 'x' || e.key === 'X' || e.key === 'Delete') handleDeleteImage();
            if (e.key === 'Escape') { onAnnotationsUpdated?.(); onClose(); }
        };
        window.addEventListener('keydown', handler);
        return () => window.removeEventListener('keydown', handler);
    }, [pendingAnnotation, pendingPolyline, drawMode, newPolylinePoints, finishPolyline, cancelPolyline, navigate, handleAcceptAll, handleRejectAll, handleWipeImage, handleDeleteImage, onClose, onAnnotationsUpdated]);

    // Zoom via mouse wheel — zoom around the cursor point
    const handleWheel = (e) => {
        e.evt.preventDefault();
        const stage = e.target.getStage();
        const pointer = stage.getPointerPosition();
        const scaleBy = 1.12;
        const oldZoom = userZoom;
        const newZoom = Math.max(0.2, Math.min(15, e.evt.deltaY < 0 ? oldZoom * scaleBy : oldZoom / scaleBy));
        const cx = Math.round((canvasSize.w - stageW) / 2);
        const cy = Math.round((canvasSize.h - stageH) / 2);
        const totalX = cx + stagePos.x;
        const totalY = cy + stagePos.y;
        const mousePointTo = {
            x: (pointer.x - totalX) / (scale * oldZoom),
            y: (pointer.y - totalY) / (scale * oldZoom),
        };
        setUserZoom(newZoom);
        setStagePos({
            x: pointer.x - mousePointTo.x * scale * newZoom - cx,
            y: pointer.y - mousePointTo.y * scale * newZoom - cy,
        });
    };

    const resetZoom = () => { setUserZoom(1); setStagePos({ x: 0, y: 0 }); };

    const handleMouseDown = (e) => {
        if (pendingAnnotation || pendingPolyline) return;
        const cls = e.target.getClassName ? e.target.getClassName() : '';
        if (cls === 'Rect' || cls === 'Group' || cls === 'Text' || cls === 'Line' || cls === 'Circle') return;
        const pos = e.target.getStage().getRelativePointerPosition();

        if (drawMode === 'polyline' || drawMode === 'segment') {
            setNewPolylinePoints(prev => [...prev, pos]);
            return;
        }
        setIsDrawing(true);
        setNewAnnotation({ x: pos.x, y: pos.y, width: 0, height: 0 });
    };

    const handleMouseMove = (e) => {
        if (drawMode === 'polyline' || drawMode === 'segment') {
            if (newPolylinePoints.length === 0) return;
            setPolylineCursor(e.target.getStage().getRelativePointerPosition());
            return;
        }
        if (!isDrawing) return;
        const pos = e.target.getStage().getRelativePointerPosition();
        setNewAnnotation(prev => ({
            ...prev,
            width: pos.x - prev.x,
            height: pos.y - prev.y,
        }));
    };

    const handleMouseUp = () => {
        if (drawMode === 'polyline' || drawMode === 'segment') return; // finished via double-click / Enter
        setIsDrawing(false);
        if (!newAnnotation || Math.abs(newAnnotation.width) < 5 / userZoom || Math.abs(newAnnotation.height) < 5 / userZoom) {
            setNewAnnotation(null);
            return;
        }
        const x = newAnnotation.width < 0 ? newAnnotation.x + newAnnotation.width : newAnnotation.x;
        const y = newAnnotation.height < 0 ? newAnnotation.y + newAnnotation.height : newAnnotation.y;
        setPendingAnnotation({ x, y, width: Math.abs(newAnnotation.width), height: Math.abs(newAnnotation.height) });
        setNewAnnotation(null);
    };

    // Switching tools mid-draw discards whatever was in progress
    const changeDrawMode = (mode) => {
        setDrawMode(mode);
        setIsDrawing(false);
        setNewAnnotation(null);
        setNewPolylinePoints([]);
        setPolylineCursor(null);
    };

    const handleClassConfirm = async (className) => {
        if (!currentImage) return;

        let payload;
        if (pendingPolyline) {
            const xs = pendingPolyline.map(p => p.x);
            const ys = pendingPolyline.map(p => p.y);
            const x1 = Math.min(...xs), x2 = Math.max(...xs);
            const y1 = Math.min(...ys), y2 = Math.max(...ys);
            const bbox = [
                (x1 + x2) / 2 / imgW,
                (y1 + y2) / 2 / imgH,
                (x2 - x1) / imgW,
                (y2 - y1) / imgH,
            ];
            payload = {
                image_id: currentImage.id,
                class_name: className,
                bbox,
                annotation_type: pendingShapeType === 'segment' ? 'segment' : 'polygon',
                points: pendingPolyline.map(p => [p.x / imgW, p.y / imgH]),
                source: 'manual',
            };
        } else if (pendingAnnotation) {
            const { x, y, width: w, height: h } = pendingAnnotation;
            const bbox = [
                (x + w / 2) / imgW,
                (y + h / 2) / imgH,
                w / imgW,
                h / imgH,
            ];
            payload = { image_id: currentImage.id, class_name: className, bbox, source: 'manual' };
        } else {
            return;
        }

        try {
            const res = await axios.post(`${API_URL}/annotations`, payload);
            setAnnotations(prev => [...prev, res.data]);
            showStatus(`+ Added "${className}"`);
        } catch {
            // silent
        }
        setPendingAnnotation(null);
        setPendingPolyline(null);
        setPendingShapeType(null);
    };

    const autoCount = annotations.filter(a => a.source !== 'manual').length;
    const drawnBox = pendingAnnotation || newAnnotation;
    const drawnPolylinePoints = pendingPolyline || newPolylinePoints;
    const progressPct = reviewImages.length > 0 ? (reviewedIds.size / reviewImages.length) * 100 : 0;

    // Class dropdown — shared between the normal view and the empty state, so
    // hitting a class with zero images doesn't trap you with no way out but Close.
    const classSwitcherEl = isClassEditMode ? (
        <select
            className="rp-class-select"
            value={activeClassName || ''}
            onChange={e => handleClassSwitch(e.target.value)}
            disabled={switchingClass}
            title="Switch which class you're editing"
        >
            {(project.classes || []).map(cls => (
                <option key={cls} value={cls}>
                    {cls}{classCounts[cls] !== undefined ? ` (${classCounts[cls]})` : ''}
                </option>
            ))}
        </select>
    ) : null;

    // ── Empty state ─────────────────────────────────────────────
    if (reviewImages.length === 0) {
        return (
            <div className="rp-overlay">
                <div className="rp-empty-card">
                    <div className="rp-empty-icon"><Check size={32} /></div>
                    <h3>Nothing to Review</h3>
                    <p>
                        {plainQueue && autoOnly && autoIds
                            ? 'No auto-annotated boxes are waiting for review.'
                            : isClassEditMode
                                ? `No images use "${activeClassName}" right now — pick another class below.`
                                : filterLabel
                                    ? 'None of these images could be loaded — they may have changed since the class list was refreshed.'
                                    : 'This project has no images yet.'}
                    </p>
                    {classSwitcherEl}
                    {plainQueue && autoOnly && autoIds && (
                        <button className="rp-btn rp-btn-neutral" onClick={() => { setAutoOnly(false); setCurrentIdx(0); }}>
                            Review all frames
                        </button>
                    )}
                    <button className="rp-btn rp-btn-neutral" onClick={onClose}>Close</button>
                </div>
            </div>
        );
    }

    return (
        <div className="rp-overlay">
            <div className="rp-shell">

                {/* ── Header ── */}
                <div className="rp-header">
                    <div className="rp-header-left">
                        <span className="rp-header-icon"><Sparkles size={20} /></span>
                        <div>
                            <div className="rp-header-title">
                                {isClassEditMode ? 'Edit Mode' : 'Review Annotations'}
                            </div>
                            <div className="rp-header-sub">
                                {project.name}
                                {isClassEditMode
                                    ? ` — Class "${activeClassName}" — ${reviewImages.length} image${reviewImages.length !== 1 ? 's' : ''}`
                                    : (filterLabel ? ` — ${filterLabel}` : '')}
                            </div>
                        </div>
                    </div>

                    <div className="rp-header-center">
                        <div className="rp-progress-track">
                            <div className="rp-progress-fill" style={{ width: `${progressPct}%` }} />
                        </div>
                        <span className="rp-progress-label">
                            {reviewedIds.size} / {reviewImages.length} reviewed
                        </span>
                    </div>

                    <div className="rp-header-right">
                        {plainQueue && (
                            <label className="rp-class-select" style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}
                                title="Show only images that still have auto-annotated boxes to verify">
                                <input type="checkbox" checked={autoOnly}
                                    onChange={e => { setAutoOnly(e.target.checked); setCurrentIdx(0); if (!e.target.checked) setAutoIds(null); }} />
                                Auto-annotated only{autoOnly && autoIds ? ` (${autoIds.size})` : ''}
                            </label>
                        )}
                        {isClassEditMode && (
                            <>
                                {classSwitcherEl}
                                <button
                                    className="rp-delete-all-btn rp-delete-class-btn"
                                    onClick={handleDeleteClassAnnotations}
                                    title={`Delete every "${activeClassName}" box across the images shown here — other classes are kept`}
                                >
                                    <Trash2 size={15} /> Delete All "{activeClassName}" Boxes
                                </button>
                            </>
                        )}
                        <button
                            className="rp-delete-all-btn"
                            onClick={handleDeleteAllProjectAnnotations}
                            title="Delete every annotation across all images in this project"
                        >
                            <Trash2 size={15} /> Delete All Annotations
                        </button>
                        <button
                            className="rp-exit-btn"
                            onClick={() => { onAnnotationsUpdated?.(); onClose(); }}
                        >
                            <X size={16} /> Exit Review
                        </button>
                    </div>
                </div>

                {/* ── Body ── */}
                <div className="rp-body">

                    {/* Image strip (left) */}
                    <div className="rp-strip">
                        <div className="rp-strip-label">Images ({reviewImages.length})</div>
                        {reviewImages.map((img, idx) => (
                            <div
                                key={img.id}
                                className={[
                                    'rp-strip-item',
                                    idx === currentIdx ? 'active' : '',
                                    reviewedIds.has(img.id) ? 'done' : '',
                                ].join(' ')}
                                onClick={() => {
                                    setCurrentIdx(idx);
                                    setPendingAnnotation(null);
                                    setNewAnnotation(null);
                                }}
                                title={img.filename}
                            >
                                <div className="rp-strip-thumb">
                                    <img
                                        src={`${BASE_URL}${img.filepath}?r=${PAGE_LOAD_BUST}`}
                                        alt={img.filename}
                                    />
                                    {reviewedIds.has(img.id) && (
                                        <div className="rp-strip-check"><Check size={12} /></div>
                                    )}
                                    {annCountCache[img.id]?.auto > 0 && (
                                        <div className="rp-strip-unverified">{annCountCache[img.id].auto}</div>
                                    )}
                                    <div className="rp-strip-count" style={{ position: 'absolute', left: 2, bottom: 2, fontSize: 10, background: 'rgba(0,0,0,.65)', color: '#fff', borderRadius: 4, padding: '0 4px' }}
                                        title="Annotations on this image">▭{annCountCache[img.id]?.total ?? img.ann_count ?? 0}</div>
                                    {annCountCache[img.id]?.auto === 0 && annCountCache[img.id]?.total > 0 && (
                                        <div className="rp-strip-allverified">✓</div>
                                    )}
                                </div>
                                <div className="rp-strip-name">{img.filename}</div>
                            </div>
                        ))}
                    </div>

                    {/* Canvas + annotation panel */}
                    <div className="rp-main">

                        {/* Canvas */}
                        <div className="rp-canvas-area">
                            {statusMsg && <div className="rp-toast">{statusMsg}</div>}

                            {loading && <div className="rp-loading-msg">Loading…</div>}

                            {currentImage && !loading && (
                                <>
                                    <div className="rp-canvas-toolbar">
                                        <span className="rp-canvas-filename">{currentImage.filename}</span>
                                        <span className="rp-canvas-dims">{imgW} × {imgH}px</span>
                                        <div className="rp-draw-mode-toggle">
                                            <button
                                                className={`rp-draw-mode-btn ${drawMode === 'box' ? 'rp-draw-mode-btn--active' : ''}`}
                                                onClick={() => changeDrawMode('box')}
                                                title="Box tool"
                                            ><Square size={13} /></button>
                                            <button
                                                className={`rp-draw-mode-btn ${drawMode === 'polyline' ? 'rp-draw-mode-btn--active' : ''}`}
                                                onClick={() => changeDrawMode('polyline')}
                                                title="Polyline tool — click to place points, double-click or Enter to finish, Esc to cancel"
                                            ><PenTool size={13} /></button>
                                            <button
                                                className={`rp-draw-mode-btn ${drawMode === 'segment' ? 'rp-draw-mode-btn--active' : ''}`}
                                                onClick={() => changeDrawMode('segment')}
                                                title="Segment tool — trace the real mask outline"
                                            ><Scissors size={13} /></button>
                                        </div>
                                        <span className="rp-canvas-hint">
                                            {(drawMode === 'polyline' || drawMode === 'segment')
                                                ? 'Click to place points · double-click or Enter to finish · Esc to cancel'
                                                : 'Draw a box to add annotation · scroll to zoom'}
                                        </span>
                                        <button className="rp-zoom-btn" onClick={() => setUserZoom(z => Math.min(15, z * 1.3))} title="Zoom in"><ZoomIn size={14} /></button>
                                        <span className="rp-zoom-pct">{Math.round(userZoom * 100)}%</span>
                                        <button className="rp-zoom-btn" onClick={() => setUserZoom(z => Math.max(0.2, z / 1.3))} title="Zoom out"><ZoomOut size={14} /></button>
                                        <button className="rp-zoom-btn" onClick={resetZoom} title="Reset zoom"><Maximize2 size={14} /></button>
                                        <span className="rp-ann-count-badge">
                                            {annotations.length} annotation{annotations.length !== 1 ? 's' : ''}
                                            {autoCount > 0 && (
                                                <span className="rp-unverified-tag">{autoCount} unverified</span>
                                            )}
                                        </span>
                                    </div>

                                    <div className="rp-stage-wrap" ref={stageWrapRef} style={{ overflow: 'hidden', cursor: 'crosshair' }}>
                                        <Stage
                                            width={canvasSize.w}
                                            height={canvasSize.h}
                                            scaleX={scale * userZoom}
                                            scaleY={scale * userZoom}
                                            x={Math.round((canvasSize.w - stageW) / 2) + stagePos.x}
                                            y={Math.round((canvasSize.h - stageH) / 2) + stagePos.y}
                                            draggable={false}
                                            onWheel={handleWheel}
                                            onDragEnd={(e) => {
                                                const cx = Math.round((canvasSize.w - stageW) / 2);
                                                const cy = Math.round((canvasSize.h - stageH) / 2);
                                                setStagePos({ x: e.target.x() - cx, y: e.target.y() - cy });
                                            }}
                                            onMouseDown={handleMouseDown}
                                            onMouseMove={handleMouseMove}
                                            onMouseUp={handleMouseUp}
                                            onDblClick={(drawMode === 'polyline' || drawMode === 'segment') ? finishPolyline : undefined}
                                        >
                                            <Layer>
                                                <CanvasImage
                                                    src={`${BASE_URL}${currentImage.filepath}?r=${PAGE_LOAD_BUST}`}
                                                    onLoad={handleImageLoad}
                                                />

                                                {annotations.map(ann => {
                                                    const bx = (ann.bbox[0] - ann.bbox[2] / 2) * imgW;
                                                    const by = (ann.bbox[1] - ann.bbox[3] / 2) * imgH;
                                                    const bw = ann.bbox[2] * imgW;
                                                    const bh = ann.bbox[3] * imgH;
                                                    const isAuto = ann.source !== 'manual';
                                                    const color = isAuto ? '#f59e0b' : '#22c55e';
                                                    const fill  = isAuto
                                                        ? 'rgba(245,158,11,0.10)'
                                                        : 'rgba(34,197,94,0.07)';
                                                    const fs   = Math.max(10, 13 / scale);
                                                    const padX = 4 / scale;
                                                    const padY = 2 / scale;
                                                    const lh   = fs + padY * 2;
                                                    const labelW = Math.min(
                                                        bw,
                                                        ann.class_name.length * fs * 0.6 + padX * 2
                                                    );

                                                    const hasOutline = (ann.annotation_type === 'polygon' || ann.annotation_type === 'segment')
                                                        && Array.isArray(ann.points) && ann.points.length >= 3;
                                                    const outlinePoints = hasOutline
                                                        ? ann.points.flatMap(([px, py]) => [px * imgW, py * imgH])
                                                        : null;

                                                    return (
                                                        <React.Fragment key={ann.id}>
                                                            {hasOutline ? (
                                                                <Line
                                                                    points={outlinePoints}
                                                                    closed
                                                                    stroke={color}
                                                                    strokeWidth={isAuto ? 2 / scale : 1.5 / scale}
                                                                    dash={isAuto ? [6 / scale, 3 / scale] : undefined}
                                                                    fill={fill}
                                                                />
                                                            ) : (
                                                                <Rect
                                                                    x={bx} y={by}
                                                                    width={bw} height={bh}
                                                                    stroke={color}
                                                                    strokeWidth={isAuto ? 2 / scale : 1.5 / scale}
                                                                    dash={isAuto ? [6 / scale, 3 / scale] : undefined}
                                                                    fill={fill}
                                                                />
                                                            )}
                                                            {/* Label pill */}
                                                            <Rect
                                                                x={bx} y={by - lh}
                                                                width={labelW} height={lh}
                                                                fill={color}
                                                                cornerRadius={2 / scale}
                                                            />
                                                            <Text
                                                                x={bx + padX} y={by - lh + padY}
                                                                text={`${ann.class_name}${isAuto ? ' ✦' : ''}`}
                                                                fontSize={fs}
                                                                fontFamily="sans-serif"
                                                                fill="#fff"
                                                                fontStyle="bold"
                                                            />

                                                            {/* Inline buttons on canvas */}
                                                            {isAuto ? (
                                                                <Group
                                                                    x={bx + bw - 44 / scale}
                                                                    y={by + 4 / scale}
                                                                >
                                                                    <Group
                                                                        onClick={() => handleRejectAnnotation(ann.id)}
                                                                        onTap={() => handleRejectAnnotation(ann.id)}
                                                                        onMouseEnter={e => { e.target.getStage().container().style.cursor = 'pointer'; }}
                                                                        onMouseLeave={e => { e.target.getStage().container().style.cursor = userZoom > 1 ? 'grab' : 'crosshair'; }}
                                                                    >
                                                                        <Rect width={18 / scale} height={18 / scale} fill="#f43f5e" cornerRadius={3 / scale} />
                                                                        <Text text="✕" fill="#fff" fontSize={12 / scale} x={5 / scale} y={3 / scale} fontStyle="bold" />
                                                                    </Group>
                                                                    <Group
                                                                        x={22 / scale}
                                                                        onClick={() => handleAcceptAnnotation(ann.id)}
                                                                        onTap={() => handleAcceptAnnotation(ann.id)}
                                                                        onMouseEnter={e => { e.target.getStage().container().style.cursor = 'pointer'; }}
                                                                        onMouseLeave={e => { e.target.getStage().container().style.cursor = userZoom > 1 ? 'grab' : 'crosshair'; }}
                                                                    >
                                                                        <Rect width={18 / scale} height={18 / scale} fill="#22c55e" cornerRadius={3 / scale} />
                                                                        <Text text="✓" fill="#fff" fontSize={12 / scale} x={4 / scale} y={3 / scale} fontStyle="bold" />
                                                                    </Group>
                                                                </Group>
                                                            ) : (
                                                                /* Delete button on canvas for verified annotations */
                                                                <Group
                                                                    x={bx + bw - 22 / scale}
                                                                    y={by + 4 / scale}
                                                                    onClick={() => handleRejectAnnotation(ann.id)}
                                                                    onTap={() => handleRejectAnnotation(ann.id)}
                                                                    onMouseEnter={e => { e.target.getStage().container().style.cursor = 'pointer'; }}
                                                                    onMouseLeave={e => { e.target.getStage().container().style.cursor = userZoom > 1 ? 'grab' : 'crosshair'; }}
                                                                >
                                                                    <Rect width={18 / scale} height={18 / scale} fill="#f43f5e" cornerRadius={3 / scale} />
                                                                    <Text text="✕" fill="#fff" fontSize={12 / scale} x={5 / scale} y={3 / scale} fontStyle="bold" />
                                                                </Group>
                                                            )}
                                                        </React.Fragment>
                                                    );
                                                })}

                                                {drawnBox && (
                                                    <Rect
                                                        x={drawnBox.x} y={drawnBox.y}
                                                        width={drawnBox.width} height={drawnBox.height}
                                                        stroke="#dc143c"
                                                        strokeWidth={2 / (scale * userZoom)}
                                                        dash={[6 / (scale * userZoom), 3 / (scale * userZoom)]}
                                                        fill="rgba(220,20,60,0.08)"
                                                    />
                                                )}

                                                {/* In-progress polyline/segment: placed points + a guide line to the cursor */}
                                                {drawnPolylinePoints.length > 0 && (
                                                    <Line
                                                        listening={false}
                                                        points={[
                                                            ...drawnPolylinePoints.flatMap(p => [p.x, p.y]),
                                                            ...(polylineCursor && !pendingPolyline ? [polylineCursor.x, polylineCursor.y] : []),
                                                        ]}
                                                        closed={!!pendingPolyline}
                                                        stroke="#dc143c"
                                                        strokeWidth={2 / (scale * userZoom)}
                                                        dash={[6 / (scale * userZoom), 3 / (scale * userZoom)]}
                                                        fill={pendingPolyline ? 'rgba(220,20,60,0.08)' : undefined}
                                                    />
                                                )}
                                            </Layer>
                                        </Stage>

                                        {(pendingAnnotation || pendingPolyline) && (
                                            <ClassPicker
                                                classes={project.classes || []}
                                                onConfirm={handleClassConfirm}
                                                onCancel={() => { setPendingAnnotation(null); setPendingPolyline(null); setPendingShapeType(null); }}
                                            />
                                        )}
                                    </div>
                                </>
                            )}
                        </div>

                        {/* Annotation review panel (right) */}
                        <div className="rp-ann-panel">
                            <div className="rp-ann-panel-header">
                                {annotations.length > 0 && (
                                    <input
                                        type="checkbox"
                                        className="rp-ann-checkbox rp-ann-select-all"
                                        checked={selectedIds.size === annotations.length}
                                        ref={el => { if (el) el.indeterminate = selectedIds.size > 0 && selectedIds.size < annotations.length; }}
                                        onChange={toggleSelectAll}
                                        title="Select all annotations on this image"
                                    />
                                )}
                                <span className="rp-ann-panel-title">Annotations ({annotations.length})</span>
                                {autoCount > 0 && (
                                    <span className="rp-unverified-pill">{autoCount} to review</span>
                                )}
                            </div>

                            <div className="rp-ann-list">
                                {!loading && annotations.length === 0 && (
                                    <div className="rp-ann-empty">
                                        No annotations on this image.<br />
                                        <span className="rp-ann-empty-hint">Draw a box to add one.</span>
                                    </div>
                                )}

                                {annotations.map(ann => {
                                    const isAuto = ann.source !== 'manual';
                                    const dotColor = isAuto ? '#f59e0b' : '#22c55e';
                                    return (
                                        <div
                                            key={ann.id}
                                            className={`rp-ann-row ${isAuto ? 'auto' : 'verified'} ${selectedIds.has(ann.id) ? 'checked' : ''}`}
                                        >
                                            <input
                                                type="checkbox"
                                                className="rp-ann-checkbox"
                                                checked={selectedIds.has(ann.id)}
                                                onChange={() => toggleSelected(ann.id)}
                                                title="Select this annotation for bulk delete"
                                            />
                                            <span className="rp-ann-dot" style={{ background: dotColor }} />
                                            <span className="rp-ann-class">{ann.class_name}</span>
                                            <span className={`rp-source-tag src-${ann.source}`}>
                                                {ann.source === 'ai_prompt' ? 'AI' : ann.source}
                                            </span>
                                            {isAuto ? (
                                                <div className="rp-ann-row-actions">
                                                    <button
                                                        className="rp-row-btn keep"
                                                        title="Keep this annotation"
                                                        onClick={() => handleAcceptAnnotation(ann.id)}
                                                    >
                                                        <Check size={14} /> Keep
                                                    </button>
                                                    <button
                                                        className="rp-row-btn remove"
                                                        title="Remove this annotation"
                                                        onClick={() => handleRejectAnnotation(ann.id)}
                                                    >
                                                        <X size={14} /> Remove
                                                    </button>
                                                </div>
                                            ) : (
                                                <div className="rp-ann-row-actions">
                                                    <span className="rp-verified-tag">verified</span>
                                                    <button
                                                        className="rp-row-btn remove"
                                                        title="Delete this verified annotation"
                                                        onClick={() => handleRejectAnnotation(ann.id)}
                                                    >
                                                        <X size={14} />
                                                    </button>
                                                </div>
                                            )}
                                        </div>
                                    );
                                })}
                            </div>

                            {/* Bulk actions */}
                            <div className="rp-bulk">
                                {selectedIds.size > 0 && (
                                    <button
                                        className="rp-bulk-btn rp-bulk-delete-selected"
                                        onClick={handleDeleteSelected}
                                        title="Delete only the checked annotations"
                                    >
                                        <Trash2 size={14} /> Delete Selected ({selectedIds.size})
                                    </button>
                                )}
                                <button
                                    className="rp-bulk-btn rp-bulk-accept"
                                    disabled={autoCount === 0}
                                    onClick={handleAcceptAll}
                                    title="Accept all auto annotations (E)"
                                >
                                    <Check size={14} /> Accept All Auto ({autoCount})
                                </button>
                                <button
                                    className="rp-bulk-btn rp-bulk-reject"
                                    disabled={autoCount === 0}
                                    onClick={handleRejectAll}
                                    title="Reject all auto annotations (R)"
                                >
                                    <X size={14} /> Reject All Auto
                                </button>
                                <button
                                    className="rp-bulk-btn rp-bulk-delete-all"
                                    disabled={annotations.length === 0}
                                    onClick={handleDeleteAllAnnotations}
                                    title="Delete every annotation on this image (including verified)"
                                >
                                    <Trash2 size={14} /> Delete All ({annotations.length})
                                </button>
                                <button
                                    className="rp-bulk-btn rp-bulk-delete-all"
                                    onClick={handleDeleteImage}
                                    title="Delete this whole image with its annotations (X)"
                                >
                                    <Trash2 size={14} /> Delete Image
                                </button>
                            </div>
                        </div>
                    </div>
                </div>

                {/* ── Footer ── */}
                <div className="rp-footer">
                    <div className="rp-footer-shortcuts">
                        <span className="rp-kbd">← →</span> Navigate
                        <span className="rp-kbd">E</span> Accept All
                        <span className="rp-kbd">R</span> Reject All
                        <span className="rp-kbd">D</span> Delete all annotations
                        <span className="rp-kbd">X</span> Delete image
                        <span className="rp-kbd">Esc</span> Exit
                    </div>

                    <div className="rp-footer-counter">
                        {currentIdx + 1} / {reviewImages.length}
                    </div>

                    <div className="rp-footer-nav">
                        <button
                            className="rp-nav-btn"
                            disabled={currentIdx === 0}
                            onClick={() => navigate(-1)}
                        >
                            <ChevronLeft size={16} /> Prev
                        </button>
                        <button
                            className="rp-nav-btn rp-nav-next"
                            disabled={currentIdx === reviewImages.length - 1}
                            onClick={() => {
                                markReviewed();
                                navigate(1);
                            }}
                        >
                            Next <ChevronRight size={16} />
                        </button>
                    </div>
                </div>
            </div>
        </div>
    );
}
