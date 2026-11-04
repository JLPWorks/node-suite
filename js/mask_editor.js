import { app } from "../../scripts/app.js";
import * as Utils from "./utils.js";

const NODE_NAME    = "JANS_MaskEditor";
const HANDLE_PX    = 10;
const MIN_CROP_PX  = 20;
const GRID_COLOR   = "rgba(255,255,255,0.22)";
const HANDLE_COLOR = "#ffffff";
const BORDER_COLOR = "#ffffff";
const DIM_COLOR    = "rgba(0,0,0,0.58)";
const ZOOM_STEP    = 0.12;
const ZOOM_MIN     = 0.15;
const ZOOM_MAX     = 20;

const CURSORS = {
	nw: "nw-resize", n: "n-resize",  ne: "ne-resize",
	w:  "w-resize",                   e:  "e-resize",
	sw: "sw-resize", s: "s-resize",  se: "se-resize",
	move: "move",  grab : "grabbing", default: "crosshair",
};

const MASK_COLORS = [
	"#ff453a", "#ff9f0a", "#ffd60a", "#30d158",
	"#0a84ff", "#bf5af2", "#ff375f", "#64d2ff",
];

const HANDLED_KEYS = new Set(["+", "-", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]);

app.registerExtension({
	name: "jans.maskeditor",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name !== NODE_NAME) return;

		const _onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function () {
			_onNodeCreated?.apply(this, arguments);
			addEditButton(this);
		};
	},
});

function addEditButton(node) {
	const btn = node.addWidget("button", "🎭️  Edit Mask Region", null, () => {
		const src = Utils.resolveImageSrc(node);
		if (!src) {
			alert("Connect an image to the node first.");
			return;
		}		
		const str = readStringFromNode(node);
		const masks = stringToMasks(str);
		openMaskEditor(node, src, masks);
	});
	btn.serialize = false;
}

function openMaskEditor(node, imageSrc, initialMasks = []) {
	const ac = new AbortController();
	const sig = { signal: ac.signal };
	
	const masks = [];
	
	const overlay = document.createElement("div");
	overlay.id = "jans-mask-editor";
	Utils.styleOverlay(overlay);

	const panel = document.createElement("div");
	Utils.stylePanel(panel);

	const titleBar = document.createElement("div");
	Utils.styleTitleBar(titleBar);
	titleBar.textContent = "Create Masks";

	const closeBtn = document.createElement("button");
	closeBtn.textContent = "✕";
	Utils.styleSecondaryBtn(closeBtn);
	closeBtn.style.padding = "2px 8px";
	closeBtn.onclick = () => destroy();
	titleBar.append(closeBtn);

	const infoBar = document.createElement("div");
	Object.assign(infoBar.style, {
		display:        "flex",
		gap:            "18px",
		color:          "#a1a1a3",
		fontSize:       "12px",
		fontVariantNumeric: "tabular-nums",
		userSelect:     "none",
		minHeight:      "16px",
	});
	
	const sizeChip   = makeInfoChip("Crop");
	const offsetChip = makeInfoChip("Offset");
	const zoomChip   = makeInfoChip("Zoom");
	
	const sizeLabel   = sizeChip.children[1];
	const offsetLabel = offsetChip.children[1];
	const zoomLabel   = zoomChip.children[1];
	
	infoBar.append(sizeChip, offsetChip, zoomChip);

	const contentArea = document.createElement("div");
	contentArea.style.cssText = "display:flex; gap:12px; padding:12px 0;";
	
	const canvas = document.createElement("canvas");
	canvas.style.cssText = "display:block; border-radius:4px; cursor:crosshair;";
	
	const sideBar = document.createElement("div");
	Utils.stylePanel(sideBar);
	Object.assign(sideBar.style, {
		width:        "180px",
		gap:          "6px",
		borderRadius: "4px",
	});
	
	const maskList = document.createElement("div");
	Object.assign(maskList.style, {
		display:       "flex",
		flexDirection: "column",
		gap:           "4px",
		overflowY:     "auto",
		maxHeight:     "calc(90vh - 150px)",
	});

	const btnRow = document.createElement("div");
	btnRow.style.cssText = "display:flex; gap:8px; justify-content:flex-end; padding-top:4px;"
	
	const resetBtn  = document.createElement("button");
	resetBtn.textContent = "Reset";
	Utils.styleSecondaryBtn(resetBtn);

	const createBtn  = document.createElement("button");
	createBtn.textContent = "Create";
	Utils.styleSecondaryBtn(createBtn);

	const applyBtn  = document.createElement("button");
	applyBtn.textContent = "Apply";
	Utils.stylePrimaryBtn(applyBtn);

	sideBar.append(maskList);
	contentArea.append(canvas, sideBar);
	btnRow.append(resetBtn, createBtn, applyBtn);
	panel.append(titleBar, infoBar, contentArea, btnRow);
	overlay.append(panel);
	document.body.append(overlay);

	const img = new Image();
	img.crossOrigin = "anonymous";

	img.onload = () => {
		const maxW = window.innerWidth  * 0.90;
		const maxH = window.innerHeight * 0.90 - 120;

		const scale   = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
		canvas.width  = Math.round(img.naturalWidth  * scale);
		canvas.height = Math.round(img.naturalHeight * scale);
		
		canvas.style.width      = canvas.width  + "px";
		canvas.style.height     = canvas.height + "px";
		canvas.style.alignSelf  = "center";
		canvas.style.flexShrink = "0";

		canvas._s    = scale;
		canvas._img  = img;
		canvas._crop = { x: 0, y: 0, w: canvas.width, h: canvas.height };
		canvas._view = { x: 0, y: 0, zoom: 1 };
		canvas._activeId = null;
		
		if (initialMasks.length) {
			let id = 0;
			for (let m of initialMasks) {
				const cx = (m.x + m.w * 0.5) * scale;
				const cy = (m.y + m.h * 0.5) * scale;
				
				const factor = Math.min(img.naturalWidth / (m.w * 1.5), img.naturalHeight / (m.h * 1.5));
				const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, factor));
				const offsetX = canvas.width  / 2 - zoom * cx;
				const offsetY = canvas.height / 2 - zoom * cy;
				
				masks.push({
					s: scale,
					crop: {
						x: m.x * scale * zoom + offsetX,
						y: m.y * scale * zoom + offsetY,
						w: m.w * scale * zoom,
						h: m.h * scale * zoom				
					},
					view: {
						x: offsetX,
						y: offsetY,
						zoom: zoom
					},
					id: id
				});
				id++;
			}
		}

		setupInteraction(canvas, sizeLabel, offsetLabel, zoomLabel, masks, sig);
		redraw(canvas, masks);
		refreshList();
	};

	img.onerror = () => {
		alert("Could not load the image.");
		destroy();
	};

	img.src = imageSrc;

	resetBtn.onclick = () => {
		canvas._crop = { x: 0, y: 0, w: canvas.width, h: canvas.height };
		canvas._view = { x: 0, y: 0, zoom: 1 };		
		canvas._activeId = null;
		redraw(canvas, masks);
		updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel);
		refreshList();
	};
	
	createBtn.onclick = () => {
		if (canvas._crop.w <= 0 || canvas._crop.h <= 0) return;
		const id = masks.length ? masks[masks.length - 1].id + 1 : 0;
		const m = { s: canvas._s, crop: { ...canvas._crop}, view: { ...canvas._view }, id: id };
		masks.push(m);
		canvas._activeId = null;
		redraw(canvas, masks);
		refreshList();
	};
	
	applyBtn.onclick = () => {
		let str = "";
		masks.forEach(m => {
			const result = toImageCoords({_s: m.s, _crop: m.crop, _view: m.view});
			const x = Math.max(0, Math.min(result.x, img.naturalWidth));
			const y = Math.max(0, Math.min(result.y, img.naturalHeight));		
			const w = Math.max(0, Math.min(result.x + result.w, img.naturalWidth)  - x);
			const h = Math.max(0, Math.min(result.y + result.h, img.naturalHeight) - y);
			str += `${x},${y},${w},${h};`;	
		});
		writeStringToNode(node, str);
		destroy();
	};

	overlay.addEventListener("mousedown", (e) => {
		if (e.target === overlay) destroy();
	}, sig);

	document.addEventListener("keydown", (e) => {
		if (e.key === "Escape") destroy();
	}, sig);

	function refreshList() {
		maskList.innerHTML = "";
		if (!masks.length) return;
		
		masks.forEach(m => {
			const row = document.createElement("div");
			const activeId = canvas._activeId;
			Object.assign(row.style, {
				display:      "flex",
				alignItems:   "center",
				gap:          "6px",
				padding:      "5px 6px",
				borderRadius: "6px",
				cursor:       "pointer",
				background:   m.id === activeId ? "#2c2c2e" : "transparent",
				transition:   "background 0.1s",
				userSelect:   "none",
			});
			row.onmouseenter = () => { if (m.id !== activeId) row.style.background = "#242426"; };
			row.onmouseleave = () => { row.style.background = m.id === activeId ? "#2c2c2e" : "transparent"; };
			row.onclick = () => {
				if (activeId !== null) saveCurrent(canvas, masks);
				canvas._activeId = m.id === activeId ? null : m.id;
				if (canvas._activeId !== null) setActive(canvas._activeId, masks, canvas);
				redraw(canvas, masks);
				updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel);
				refreshList();
			};
			
			const icon = document.createElement("div");
			Object.assign(icon.style, {
				width:           "9px",
				height:          "9px",
				borderRadius:    "50%",
				backgroundColor: MASK_COLORS[m.id % MASK_COLORS.length],
				opacity:         1,
			});
			
			const name = document.createElement("span");
			Object.assign(name.style, {
				flex:       "1",
				color:      m.id === activeId ? "#e5e5e7" : "#a1a1a3",
				fontSize:   "11px",
				overflow:   "hidden",
				textOverflow: "ellipsis",
				whiteSpace: "nowrap",
			});
			name.textContent = `MASK ${m.id}`;
			
			const delBtn = document.createElement("button");
			delBtn.textContent = "✕";
			Utils.styleSecondaryBtn(delBtn);
			Object.assign(delBtn.style, {
				background:   "transparent",
				color:        "#ff453a",
				fontSize:     "10px",
				padding:      "3px 4px",
				lineHeight:   "1",
			});
			delBtn.onmouseenter = () => (delBtn.style.background = "#48484a");
			delBtn.onmouseleave = () => (delBtn.style.background = "transparent");
			delBtn.onclick = (e) => {
				e.stopPropagation();
				const i = masks.findIndex(mask => mask.id === m.id);
				if (i !== -1) masks.splice(i, 1);
				if (m.id === activeId) canvas._activeId = null;
				redraw(canvas, masks);
				refreshList();				
			};
			
			row.append(icon, name, delBtn);
			maskList.append(row);
		});
	}

	function destroy() {
		ac.abort();
		overlay.parentNode?.removeChild(overlay);
	}
}

function makeInfoChip(prefix) {
	const wrap = document.createElement("span");
	const label = document.createElement("span");
	label.style.color = "#636366";
	label.textContent = prefix + ":  ";
	
	const value = document.createElement("span");
	value.style.color = "#e5e5e7";
	value.textContent = "—";
	
	wrap.append(label, value);
	return wrap;
}

function setupInteraction(canvas, sizeLabel, offsetLabel, zoomLabel, masks, sig) {
	let mode        = null;
	let dragOrigin  = null;
	let crop        = null;
	let lockRatio   = false;

	document.addEventListener("keydown", (e) => { if (e.key === "Shift") lockRatio = true;  }, sig);	
	document.addEventListener("keyup",   (e) => { if (e.key === "Shift") lockRatio = false; }, sig);
	
	canvas.addEventListener("wheel", (e) => {
		e.preventDefault();
		const view = canvas._view;
		const {x: mx, y: my} = Utils.screenToCanvas(e, canvas);

		const direction = e.deltaY < 0 ? 1 : -1;
		const factor = 1 + direction * ZOOM_STEP;
		const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.zoom * factor));
		const ratio = zoom / view.zoom;

		view.x = mx - ratio * (mx - view.x);
		view.y = my - ratio * (my - view.y);
		view.zoom = zoom;

		clampView(canvas);
		redraw(canvas, masks);
		updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel);
	}, { passive: false, signal: sig.signal });	
	
	document.addEventListener("keydown", (e) => {		
		if (HANDLED_KEYS.has(e.key)) {
			e.preventDefault();
			e.stopPropagation();
		}
		
		const view = canvas._view;
		let delta = 0;
		let offsetX = 0;
		let offsetY = 0;
		
		if (e.key === "+") delta = 1;
		if (e.key === "-") delta = -1;
		if (e.key === "ArrowLeft")  offsetX = -1;
		if (e.key === "ArrowRight") offsetX = 1;
		if (e.key === "ArrowUp")    offsetY = -1;
		if (e.key === "ArrowDown")  offsetY = 1;
		
		const cx = Math.round(canvas.width  / 2);
		const cy = Math.round(canvas.height / 2);

		const factor = 1 + delta * ZOOM_STEP;
		const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.zoom * factor));
		const ratio = zoom / view.zoom;

		view.x = cx - ratio * (cx - view.x + offsetX);
		view.y = cy - ratio * (cy - view.y + offsetY);
		view.zoom = zoom;

		clampView(canvas);
		redraw(canvas, masks);
		updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel);
	}, sig);	
	
	canvas.addEventListener("mousedown", (e) => {
		e.preventDefault();
		
		if (e.button === 1) {
			mode = "pan";
			dragOrigin = { x: e.clientX, y: e.clientY };
			crop = { ...canvas._view };
			canvas.style.cursor = CURSORS.grab;
			return;
		}		
	
		const {x: mx, y: my} = Utils.screenToCanvas(e, canvas);
		dragOrigin = {x: mx, y: my}
		crop = { ...canvas._crop };

		const handle = hitHandle(mx, my, canvas._crop);
		const inside = hitInside(mx, my, canvas._crop);
		
		if (handle) {
			mode = handle;
		} else if (inside) {
			mode = "move";
		} else {
			mode = "draw";
		}
	}, sig);
	
	document.addEventListener("mousemove", (e) => {
		const { x: mx, y: my } = Utils.screenToCanvas(e, canvas);

		if (mode === "pan") {
			const dx = e.clientX - dragOrigin.x;
			const dy = e.clientY - dragOrigin.y;
			canvas._view.x = crop.x + dx;
			canvas._view.y = crop.y + dy;
			clampView(canvas);
			redraw(canvas, masks);
			updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel);
			return;
		}

		if (!mode) {
			const handle = hitHandle(mx, my, canvas._crop);
			const inside = hitInside(mx, my, canvas._crop);
			
			if (handle) {
				canvas.style.cursor = CURSORS[handle];
			} else if (inside) {
				canvas.style.cursor = CURSORS.move;
			} else {
				canvas.style.cursor = CURSORS.default;
			}			
			return;
		}

		const clamped = clampPoint(mx, my, canvas);
		const dx = clamped.x - dragOrigin.x;
		const dy = clamped.y - dragOrigin.y;

		if (mode === "draw") {
			const size = lockRatio ? Math.min(Math.abs(dx), Math.abs(dy)) : null;
			canvas._crop = {
				x: dx < 0 ? dragOrigin.x - (size ?? Math.abs(dx)) : dragOrigin.x,
				y: dy < 0 ? dragOrigin.y - (size ?? Math.abs(dy)) : dragOrigin.y,
				w: size ?? Math.abs(dx),
				h: size ?? Math.abs(dy),
			};
		} else if (mode === "move") {
			canvas._crop = { x: crop.x + dx, y: crop.y + dy, w: crop.w, h: crop.h };
		} else {
			canvas._crop = resizeCrop(mode, crop, clamped.x, clamped.y, canvas, lockRatio);
		}
		
		canvas._crop = clampRect(canvas._crop, canvas);
		redraw(canvas, masks);
		updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel);
	}, sig);

	document.addEventListener("mouseup", () => { mode = null; canvas.style.cursor = CURSORS.default; }, sig);
	
	updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel);
}

function getHandles(r) {
	const cx = r.x + r.w / 2;
	const cy = r.y + r.h / 2;
	
	return {
		nw: { x: r.x,        y: r.y        },
		n:  { x: cx,         y: r.y        },
		ne: { x: r.x + r.w,  y: r.y        },
		w:  { x: r.x,        y: cy         },
		e:  { x: r.x + r.w,  y: cy         },
		sw: { x: r.x,        y: r.y + r.h  },
		s:  { x: cx,         y: r.y + r.h  },
		se: { x: r.x + r.w,  y: r.y + r.h  },
	};
}

function hitHandle(mx, my, r) {
	for (const [name, pt] of Object.entries(getHandles(r))) {
		if (Math.abs(mx - pt.x) <= HANDLE_PX && Math.abs(my - pt.y) <= HANDLE_PX)
			return name;
	}
	return null;
}

function hitInside(mx, my, r) {
	return mx > r.x + HANDLE_PX && mx < r.x + r.w - HANDLE_PX &&
		   my > r.y + HANDLE_PX && my < r.y + r.h - HANDLE_PX;
}

function resizeCrop(handle, r, mx, my, canvas, lockRatio) {
	let { x, y, w, h } = r;	
	if (handle.includes("e")) w = Math.min(Math.max(MIN_CROP_PX, mx - x), canvas.width  - x);
	if (handle.includes("s")) h = Math.min(Math.max(MIN_CROP_PX, my - y), canvas.height - y);
	if (handle.includes("w")) { const nx = Math.max(0, Math.min(mx, x + w - MIN_CROP_PX)); w = x + w - nx; x = nx; }
	if (handle.includes("n")) { const ny = Math.max(0, Math.min(my, y + h - MIN_CROP_PX)); h = y + h - ny; y = ny; }
	
	if (lockRatio) {
		if (handle === "nw")               { const s = Math.min(w, h); x = x + w - s; y = y + h - s; w = s; h = s; }
		if (handle === "sw")               { const s = Math.min(w, h); x = x + w - s; w = s; h = s; }
		if (["ne", "se"].includes(handle)) { w = h; }
		if (["n", "s"].includes(handle))   { x = x + (w - h) / 2; w = h; }
		if (["w", "e"].includes(handle))   { y = y + (h - w) / 2; h = w; }
	}
	return { x, y, w, h };
}

function clampRect(r, canvas) {
	r.w = Math.max(MIN_CROP_PX, Math.min(r.w, canvas.width));
	r.h = Math.max(MIN_CROP_PX, Math.min(r.h, canvas.height));
	r.x = Math.max(0, Math.min(r.x, canvas.width  - r.w));
	r.y = Math.max(0, Math.min(r.y, canvas.height - r.h));
	return r;
}

function clampPoint(x, y, canvas) {
	return { 
		x: Math.max(0, Math.min(x, canvas.width)),
		y: Math.max(0, Math.min(y, canvas.height)),
	};
}

function clampView(canvas) {
	const view   = canvas._view;
	const margin = 40;
	const w = canvas.width  * view.zoom;
	const h = canvas.height * view.zoom;

	view.x = Math.min(canvas.width  - margin, Math.max(margin - w, view.x));
	view.y = Math.min(canvas.height - margin, Math.max(margin - h, view.y));
}

function redraw(canvas, masks = []) {
	const ctx  = canvas.getContext("2d");
	const crop = canvas._crop;
	const view = canvas._view;
	
	const scale = canvas._s * view.zoom;
	const scaledW = scale < 0.5 ? canvas._img.naturalWidth  * scale : canvas._img.naturalWidth;
	const scaledH = scale < 0.5 ? canvas._img.naturalHeight * scale : canvas._img.naturalHeight;
	const img = Utils.stepDownScale(canvas._img, scaledW, scaledH);

	ctx.save();
	ctx.setTransform(1, 0, 0, 1, 0, 0);
	ctx.clearRect(0, 0, canvas.width, canvas.height);
	ctx.restore();

	ctx.save();
	ctx.setTransform(view.zoom, 0, 0, view.zoom, view.x, view.y);
	ctx.globalAlpha = 1;
	ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
	ctx.fillStyle = DIM_COLOR;
	ctx.fillRect(0, 0, canvas.width, canvas.height);

	ctx.setTransform(1, 0, 0, 1, 0, 0);
	ctx.save();
	ctx.beginPath();
	ctx.rect(crop.x, crop.y, crop.w, crop.h);
	ctx.clip();
	ctx.setTransform(view.zoom, 0, 0, view.zoom, view.x, view.y);
	ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
	ctx.restore();	
	
	if (masks.length) {
		ctx.save();
		ctx.setTransform(view.zoom, 0, 0, view.zoom, view.x, view.y);
		masks.forEach(m => {
			if (m.id === canvas._activeId) return;
			const { x, y, w, h } = toImageCoords({_s: m.s, _crop: m.crop, _view: m.view});
			const s = canvas._s;
			ctx.save();
			ctx.strokeStyle = MASK_COLORS[m.id % MASK_COLORS.length];
			ctx.lineWidth   = 1.5 / view.zoom;
			ctx.strokeRect(x * s + 0.5, y * s + 0.5, w * s, h * s);
			ctx.restore();
		});
		ctx.restore();
	}
	
	ctx.strokeStyle = BORDER_COLOR;
	ctx.lineWidth   = 1.5;
	ctx.strokeRect(crop.x + 0.5, crop.y + 0.5, crop.w, crop.h);

	ctx.strokeStyle = GRID_COLOR;
	ctx.lineWidth   = 0.8;
	for (let i = 1; i < 3; i++) {
		const gx = crop.x + (crop.w / 3) * i;
		const gy = crop.y + (crop.h / 3) * i;
		ctx.beginPath(); ctx.moveTo(gx, crop.y); ctx.lineTo(gx, crop.y + crop.h); ctx.stroke();
		ctx.beginPath(); ctx.moveTo(crop.x, gy); ctx.lineTo(crop.x + crop.w, gy); ctx.stroke();
	}

	drawEdgeLabels(ctx, crop, canvas._s, view.zoom);
	drawHandles(ctx, crop);
	ctx.restore();
}

function drawEdgeLabels(ctx, crop, scale, zoom) {
	const realW = Math.round((crop.w / scale) / zoom);
	const realH = Math.round((crop.h / scale) / zoom);
	ctx.font      = "bold 11px 'Segoe UI', system-ui, sans-serif";
	ctx.textAlign = "center";

	const LABEL_PADDING = 3;
	const LABEL_H       = 16;

	Utils.drawPill(ctx, crop.x + crop.w / 2, crop.y - LABEL_H / 2 - 2,
					`${realW} px`, LABEL_PADDING, LABEL_H);

	Utils.drawPill(ctx, crop.x + crop.w / 2, crop.y + crop.h + LABEL_H / 2 + 2,
					`${realW} px`, LABEL_PADDING, LABEL_H);

	ctx.save();
	ctx.translate(crop.x - LABEL_H / 2 - 2, crop.y + crop.h / 2);
	ctx.rotate(-Math.PI / 2);
	Utils.drawPill(ctx, 0, 0, `${realH} px`, LABEL_PADDING, LABEL_H);
	ctx.restore();

	ctx.save();
	ctx.translate(crop.x + crop.w + LABEL_H / 2 + 2, crop.y + crop.h / 2);
	ctx.rotate(Math.PI / 2);
	Utils.drawPill(ctx, 0, 0, `${realH} px`, LABEL_PADDING, LABEL_H);
	ctx.restore();
}

function drawHandles(ctx, crop) {
	for (const pt of Object.values(getHandles(crop))) {
		ctx.fillStyle = "rgba(0,0,0,0.4)";
		ctx.fillRect(pt.x - HANDLE_PX / 2 + 1, pt.y - HANDLE_PX / 2 + 1, HANDLE_PX, HANDLE_PX);
		
		ctx.fillStyle = HANDLE_COLOR;
		ctx.fillRect(pt.x - HANDLE_PX / 2, pt.y - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
	}
}

function updateLabels(canvas, sizeLabel, offsetLabel, zoomLabel) {
    if (!canvas._crop || !canvas._s) return;
    const { x, y, w, h } = canvas._crop;
    const s = canvas._s;
    const v = canvas._view;

    const x1 = (x - v.x) / v.zoom / s;
    const y1 = (y - v.y) / v.zoom / s;
    const w1 = w / v.zoom / s;
    const h1 = h / v.zoom / s;

    sizeLabel.textContent   = `${Math.round(w1)} × ${Math.round(h1)} px`;
    offsetLabel.textContent = `${Math.round(x1)}, ${Math.round(y1)}`;
    zoomLabel.textContent   = `${Math.round(v.zoom * 100)}%`;
}

function saveCurrent(canvas, masks) {
	const i = masks.findIndex(m => m.id === canvas._activeId);
	masks[i] = { s: canvas._s, crop: { ...canvas._crop }, view: { ...canvas._view }, id: canvas._activeId };
}

function setActive(id, masks, canvas) {
	const i = masks.findIndex(m => m.id === id);
	canvas._s = masks[i].s;
	canvas._crop = { ...masks[i].crop }; 
	canvas._view = { ...masks[i].view };
}

function toImageCoords(canvas) {
	const c = canvas._crop;
	const s = canvas._s;
	const v = canvas._view;
	
	const x1 = (c.x - v.x) / v.zoom;
	const y1 = (c.y - v.y) / v.zoom;
	const x2 = (c.x + c.w - v.x) / v.zoom;
	const y2 = (c.y + c.h - v.y) / v.zoom;
	
	return {
		x: Math.round(x1 / s),
		y: Math.round(y1 / s),
		w: Math.max(1, Math.round((x2 - x1) / s)),
		h: Math.max(1, Math.round((y2 - y1) / s)),
	}
}

function stringToMasks(str) {
	const masks = [];
	if (str === "") return masks;
	
	const items = str.split(";");
	for (let item of items) {
		if (item === "") continue;
		const [x, y, w, h] = item.split(',').map(Number);
		masks.push({ x, y, w, h });
	}
	return masks;
}

function readStringFromNode(node) {
	let str = "";
	const widget = node.widgets?.find((wg) => wg.name === "string");
	if (widget) str = widget.value.trim();
	return str;
}

function writeStringToNode(node, str) {
	const set = (name, val) => {
		const widget = node.widgets?.find((wg) => wg.name === name);
		if (!widget) return;
		widget.value = val;
		widget.callback?.(val, app.canvas, node, undefined, undefined);
	};
	set("string", str);
	node.graph?.setDirtyCanvas(true, true);
}
