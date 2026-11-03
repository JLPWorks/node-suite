import { app } from "../../scripts/app.js";
import * as Utils from "./utils.js";

const NODE_NAME    = "JANS_MaskDrawer";
const DEFAULT_SIZE = 10;
const DIM_COLOR    = "rgba(0,0,0,0.58)";
const ZOOM_STEP    = 0.12;
const ZOOM_MIN     = 0.15;
const ZOOM_MAX     = 20;
const FILL_MAX     = 2000;

const HANDLED_KEYS = new Set(["+", "-", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]);

app.registerExtension({
	name: "jans.maskdrawer",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name !== NODE_NAME) return;

		const _onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function () {
			_onNodeCreated?.apply(this, arguments);
			addEditButton(this);
			this.setSize([210, 120]);
			this.resizable = true;
		};
	},
});

function addEditButton(node) {
	const btn = node.addWidget("button", "✏️  Draw Mask Region", null, () => {
		const src = Utils.resolveImageSrc(node);
		if (!src) {
			alert("Connect an image to the node first.");
			return;
		}
		const str = readStringFromNode(node);
		openMaskDrawer(node, src, str);
	});
	btn.serialize = false;
}

function openMaskDrawer(node, imageSrc, existingMask) {
	const ac = new AbortController();
	const sig = { signal: ac.signal };
	
	const overlay = document.createElement("div");
	overlay.id = "jans-mask-drawer";
	Utils.styleOverlay(overlay);

	const panel = document.createElement("div");
	Utils.stylePanel(panel);

	const titleBar = document.createElement("div");
	Utils.styleTitleBar(titleBar);
	titleBar.textContent = "Draw Mask";

	const closeBtn = document.createElement("button");
	closeBtn.textContent = "✕";
	Utils.styleSecondaryBtn(closeBtn);
	closeBtn.style.padding = "2px 8px";
	closeBtn.onclick = () => destroy();
	titleBar.append(closeBtn);
	
	const toolBar = document.createElement("div");
	Object.assign(toolBar.style, {
		display:        "flex",
		justifyContent: "space-between",
		alignItems:     "center",
		userSelect:     "none",
		minHeight:      "16px",
	});
	
	const toolBtns = document.createElement("div");
	toolBtns.style.cssText = "display:flex; gap:6px;";	

	const drawBtn = document.createElement("button");
	drawBtn.textContent = "🖌️";
	Utils.styleSecondaryBtn(drawBtn);
	drawBtn.style.padding = "4px 10px";
	
	const eraseBtn = document.createElement("button");
	eraseBtn.textContent = "🧽️";
	Utils.styleSecondaryBtn(eraseBtn);
	eraseBtn.style.padding = "4px 10px";
	
	const bucketBtn = document.createElement("button");
	bucketBtn.textContent = "🪣️";
	Utils.styleSecondaryBtn(bucketBtn);
	bucketBtn.style.padding = "4px 10px";
	
	toolBtns.append(drawBtn, eraseBtn, bucketBtn);
	
	const sizeWrap  = document.createElement("div");
	sizeWrap.style.cssText = "display:flex; align-items:center; gap:6px; justify-content:flex-end;";	
	
	const sizeLabel = document.createElement("span");
	sizeLabel.textContent = "Size:";
	sizeLabel.style.cssText = "color:#a1a1a3; font-size:13px; white-space:nowrap;";
	
	const sizeSlider = document.createElement("input");
	Utils.styleSlider(sizeSlider);
	sizeSlider.type  = "range";
	sizeSlider.min   = 1;
	sizeSlider.max   = 100;
	sizeSlider.value = DEFAULT_SIZE;
	sizeSlider.style.width = "60px";	
	
	const sizeInput = document.createElement("input");
	sizeInput.value = DEFAULT_SIZE;
	Object.assign(sizeInput.style, {
		width:        "36px",
		height:       "20px",
		fontSize:     "13px",
		color:        "#e5e5e7",
		background:   "#3a3a3c",
		border:       "none",
		borderRadius: "4px",
		padding:      "0 4px",
		textAlign:    "center",
	});
	
	
	sizeWrap.append(sizeLabel, sizeSlider, sizeInput);
	
	const baseCanvas = document.createElement("canvas");
	baseCanvas.style.cssText = "display:block; border-radius:4px; cursor:crosshair;";
	
	const paintCanvas = document.createElement("canvas");
	const tmpCanvas   = document.createElement("canvas");

	const btnRow = document.createElement("div");
	btnRow.style.cssText = "display:flex; gap:8px; justify-content:flex-end; padding-top:4px;"
	
	const clearBtn  = document.createElement("button");
	clearBtn.textContent = "Clear";
	Utils.styleSecondaryBtn(clearBtn);
	
	const resetBtn  = document.createElement("button");
	resetBtn.textContent = "Reset";
	Utils.styleSecondaryBtn(resetBtn);

	const applyBtn  = document.createElement("button");
	applyBtn.textContent = "Apply";
	Utils.stylePrimaryBtn(applyBtn);

	toolBar.append(toolBtns, sizeWrap);
	btnRow.append(clearBtn, resetBtn, applyBtn);	
	panel.append(titleBar, toolBar, baseCanvas, btnRow);
	overlay.append(panel);
	document.body.append(overlay);

	const img = new Image();
	img.crossOrigin = "anonymous";

	img.onload = () => {
		const maxW = window.innerWidth  * 0.90;
		const maxH = window.innerHeight * 0.90 - 120;

		const scale   = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
		baseCanvas.width  = Math.round(img.naturalWidth  * scale);
		baseCanvas.height = Math.round(img.naturalHeight * scale);

		baseCanvas._s    = scale;
		baseCanvas._img  = img;
		baseCanvas._view = { x: 0, y: 0, zoom: 1 };		
		
		paintCanvas.width  = img.naturalWidth;
		paintCanvas.height = img.naturalHeight;
		tmpCanvas.width    = img.naturalWidth;
		tmpCanvas.height   = img.naturalHeight;
		
		paintCanvas.style.width  = baseCanvas.width  + "px";
		paintCanvas.style.height = baseCanvas.height + "px";
		paintCanvas._mode  = null;
		paintCanvas._brushSize = DEFAULT_SIZE;
		
		if (existingMask !== "") loadMask(baseCanvas, paintCanvas, tmpCanvas, existingMask);

		setupInteraction(baseCanvas, paintCanvas, tmpCanvas, sig);
		redraw(baseCanvas, paintCanvas, tmpCanvas);
	};

	img.onerror = () => {
		alert("Could not load the image.");
		destroy();
	};

	img.src = imageSrc;	
	
	sizeSlider.oninput  = (e) => setSize(e.target.value);
	sizeInput.onchange  = (e) => setSize(e.target.value);
	
	drawBtn.onmouseenter = () => { if (paintCanvas._mode !== "draw") drawBtn.style.background = "#48484a"; };
	drawBtn.onmouseleave = () => { if (paintCanvas._mode !== "draw") drawBtn.style.background = "#3a3a3c"; };
	drawBtn.onclick = () => {
		paintCanvas._mode = paintCanvas._mode !== "draw" ? "draw" : null;
		refresh();
	};
	
	eraseBtn.onmouseenter = () => { if (paintCanvas._mode !== "erase") eraseBtn.style.background = "#48484a"; };
	eraseBtn.onmouseleave = () => { if (paintCanvas._mode !== "erase") eraseBtn.style.background = "#3a3a3c"; };	
	eraseBtn.onclick = () => {
		paintCanvas._mode = paintCanvas._mode !== "erase" ? "erase" : null;
		refresh();
	};
	
	bucketBtn.onmouseenter = () => { if (paintCanvas._mode !== "bucket") bucketBtn.style.background = "#48484a"; };
	bucketBtn.onmouseleave = () => { if (paintCanvas._mode !== "bucket") bucketBtn.style.background = "#3a3a3c"; };	
	bucketBtn.onclick = () => {
		paintCanvas._mode = paintCanvas._mode !== "bucket" ? "bucket" : null;
		refresh();
	};
	
	clearBtn.onclick = () => {
		const ctx = paintCanvas.getContext("2d");
		ctx.save();
		ctx.clearRect(0, 0, paintCanvas.width, paintCanvas.height);
		ctx.restore();
		redraw(baseCanvas, paintCanvas, tmpCanvas);
	};

	resetBtn.onclick = () => {
		baseCanvas._view = { x: 0, y: 0, zoom: 1 };
		redraw(baseCanvas, paintCanvas, tmpCanvas);
	};

	applyBtn.onclick = () => {
		const data = Utils.flattenImage(paintCanvas);
		writeStringToNode(node, data);
		destroy();
	};

	overlay.addEventListener("mousedown", (e) => {
		if (e.target === overlay) destroy();
	}, sig);

	document.addEventListener("keydown", (e) => {
		if (e.key === "Escape") destroy();
	}, sig);
	
	function setSize(value) {
		value = Math.max(1, parseInt(value) || DEFAULT_SIZE);
		paintCanvas._brushSize = value;
		sizeSlider.value = Math.min(value, 100);
		sizeInput.value  = value;
	}
	
	function refresh() {
		drawBtn.style.background  = paintCanvas._mode === "draw"  ? "#48484a"           : "#3a3a3c";
		drawBtn.style.boxShadow   = paintCanvas._mode === "draw"  ? "0 0 0 1px #00aaff" : "none";
		eraseBtn.style.background = paintCanvas._mode === "erase" ? "#48484a"           : "#3a3a3c";
		eraseBtn.style.boxShadow  = paintCanvas._mode === "erase" ? "0 0 0 1px #00aaff" : "none";
		bucketBtn.style.background = paintCanvas._mode === "bucket" ? "#48484a"           : "#3a3a3c";
		bucketBtn.style.boxShadow  = paintCanvas._mode === "bucket" ? "0 0 0 1px #00aaff" : "none";
	}

	function destroy() {
		ac.abort();
		overlay.parentNode?.removeChild(overlay);
	}
}

function setupInteraction(baseCanvas, paintCanvas, tmpCanvas, sig) {
	let dragOrigin  = null;
	let offset      = null;
	let panning     = false;
	let painting    = false;
	let holdShift   = false;
	let lastPt      = null;
	
	document.addEventListener("keydown", (e) => { if (e.key === "Shift") holdShift = true;  }, sig);	
	document.addEventListener("keyup",   (e) => { if (e.key === "Shift") holdShift = false; }, sig);	
	
	baseCanvas.addEventListener("wheel", (e) => {
		e.preventDefault();
		const view = baseCanvas._view;
		const {x: mx, y: my} = Utils.screenToCanvas(e, baseCanvas);

		const direction = e.deltaY < 0 ? 1 : -1;
		const factor = 1 + direction * ZOOM_STEP;
		const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.zoom * factor));
		const ratio = zoom / view.zoom;

		view.x = mx - ratio * (mx - view.x);
		view.y = my - ratio * (my - view.y);
		view.zoom = zoom;

		clampView(baseCanvas);
		redraw(baseCanvas, paintCanvas, tmpCanvas);
	}, { passive: false, signal: sig.signal });	
	
	document.addEventListener("keydown", (e) => {
		if (HANDLED_KEYS.has(e.key)) {
			e.preventDefault();
			e.stopPropagation();
		}
		
		const view = baseCanvas._view;
		let delta = 0;
		let offsetX = 0;
		let offsetY = 0;
		
		if (e.key === "+") delta = 1;
		if (e.key === "-") delta = -1;
		if (e.key === "ArrowLeft")  offsetX = -1;
		if (e.key === "ArrowRight") offsetX = 1;
		if (e.key === "ArrowUp")    offsetY = -1;
		if (e.key === "ArrowDown")  offsetY = 1;
		
		const cx = Math.round(baseCanvas.width  / 2);
		const cy = Math.round(baseCanvas.height / 2);

		const factor = 1 + delta * ZOOM_STEP;
		const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.zoom * factor));
		const ratio = zoom / view.zoom;

		view.x = cx - ratio * (cx - view.x + offsetX);
		view.y = cy - ratio * (cy - view.y + offsetY);
		view.zoom = zoom;

		clampView(baseCanvas);
		redraw(baseCanvas, paintCanvas, tmpCanvas);
	}, sig);	
	
	baseCanvas.addEventListener("mousedown", (e) => {
		if (e.button !== 1) return;
		e.preventDefault();

		panning = true;
		dragOrigin = { x: e.clientX, y: e.clientY };
		offset = { ...baseCanvas._view };
		baseCanvas.style.cursor = "grabbing";
	}, sig);
	
	document.addEventListener("mousemove", (e) => {
		if (!panning) return;
		const dx = e.clientX - dragOrigin.x;
		const dy = e.clientY - dragOrigin.y;
		baseCanvas._view.x = offset.x + dx;
		baseCanvas._view.y = offset.y + dy;
		clampView(baseCanvas);
		redraw(baseCanvas, paintCanvas, tmpCanvas);
	}, sig);
	
	baseCanvas.addEventListener("mousedown", (e) => {
		if (e.button !== 0 || (paintCanvas._mode !== "draw" && paintCanvas._mode !== "erase")) return;
		painting = true;
		const {x: mx, y: my} = Utils.screenToCanvas(e, baseCanvas);
		
		if (holdShift) {
			paintAt(mx, my, false);
		} else {
			lastPt = null;
			paintAt(mx, my, true);
		}	
	}, sig);
	
	baseCanvas.addEventListener("mousedown", (e) => {
		if (e.button !== 0 || paintCanvas._mode !== "bucket") return;
		const { x: mx, y: my } = Utils.screenToCanvas(e, baseCanvas);
		const view = baseCanvas._view;
		const imgX = Math.floor((mx - view.x) / view.zoom / baseCanvas._s);
		const imgY = Math.floor((my - view.y) / view.zoom / baseCanvas._s);
		if (imgX < 0 || imgX >= paintCanvas.width || imgY < 0 || imgY >= paintCanvas.height) return;
		bucketFill(paintCanvas, imgX, imgY);
		redraw(baseCanvas, paintCanvas, tmpCanvas);
	}, sig);

	document.addEventListener("mousemove", (e) => {
		if (!painting || holdShift) return;
		const {x: mx, y: my} = Utils.screenToCanvas(e, baseCanvas);
		paintAt(mx, my, false);
	}, sig);

	document.addEventListener("mouseup", () => {
		panning  = false;
		painting = false;
		baseCanvas.style.cursor = "crosshair";
	}, sig);	
	
	function paintAt(x, y, isFirst) {
		const view = baseCanvas._view;
		const imgX = (x - view.x) / view.zoom / baseCanvas._s;
		const imgY = (y - view.y) / view.zoom / baseCanvas._s;
		
		const mode      = paintCanvas._mode;
		const brushSize = paintCanvas._brushSize;
		const ctx       = paintCanvas.getContext("2d");
		
		ctx.globalCompositeOperation = mode === "erase" ? "destination-out" : "source-over";
		ctx.fillStyle   = "#ffffff";
		ctx.strokeStyle = "#ffffff";
		ctx.lineWidth   = brushSize;
		ctx.lineCap     = "round";
		ctx.lineJoin    = "round";

		if (isFirst || !lastPt) {
			ctx.beginPath();
			ctx.arc(imgX, imgY, brushSize / 2, 0, Math.PI * 2);
			ctx.fill();
		} else {
			ctx.beginPath();
			ctx.moveTo(lastPt.x, lastPt.y);
			ctx.lineTo(imgX, imgY);
			ctx.stroke();
		}
		lastPt = { x: imgX, y: imgY };

		redraw(baseCanvas, paintCanvas, tmpCanvas);
	}
}

function clampView(canvas) {
	const view   = canvas._view;
	const margin = 40;
	const w = canvas.width  * view.zoom;
	const h = canvas.height * view.zoom;

	view.x = Math.min(canvas.width  - margin, Math.max(margin - w, view.x));
	view.y = Math.min(canvas.height - margin, Math.max(margin - h, view.y));
}

function bucketFill(paintCanvas, startX, startY) {
    const ctx = paintCanvas.getContext("2d");
    const w = paintCanvas.width;
    const h = paintCanvas.height;
    const imageData = ctx.getImageData(0, 0, w, h);
    const data = imageData.data;

    const idx  = (x, y) => (y * w + x) * 4;
    const getA = (x, y) => data[idx(x, y) + 3];
    const targetA = getA(startX, startY);

    if (targetA === 255) return;

    const tolerance = 30;
    const stack = [[startX, startY]];
    const visited = new Uint8Array(w * h);
	const toFill = [];
	
    while (stack.length) {
        const [x, y] = stack.shift();
        if (x < 0 || x >= w || y < 0 || y >= h) continue;
        if (visited[y * w + x]) continue;
        if (Math.abs(getA(x, y) - targetA) > tolerance) continue;

        visited[y * w + x] = 1;
		
		toFill.push(idx(x, y));
		if (toFill.length > FILL_MAX * FILL_MAX) { alert("Region too large to fill."); return; }

        stack.push([x+1, y], [x-1, y], [x, y+1], [x, y-1]);
    }
	
	for (const i of toFill) {
		data[i] = data[i+1] = data[i+2] = data[i+3] = 255;
	}

    ctx.putImageData(imageData, 0, 0);
}

function redraw(baseCanvas, paintCanvas, tmpCanvas) {
	const base = baseCanvas.getContext("2d");
	const view = baseCanvas._view;
	
	const scale = baseCanvas._s * view.zoom;
	const scaledW = scale < 0.5 ? baseCanvas._img.naturalWidth  * scale : baseCanvas._img.naturalWidth;
	const scaledH = scale < 0.5 ? baseCanvas._img.naturalHeight * scale : baseCanvas._img.naturalHeight;
	const img = Utils.stepDownScale(baseCanvas._img, scaledW, scaledH);

	base.save();
	base.setTransform(1, 0, 0, 1, 0, 0);
	base.clearRect(0, 0, baseCanvas.width, baseCanvas.height);
	base.fillStyle = DIM_COLOR;
	base.fillRect(0, 0, baseCanvas.width, baseCanvas.height);
	base.restore();

	base.save();
	base.setTransform(view.zoom, 0, 0, view.zoom, view.x, view.y);
	base.drawImage(img, 0, 0, baseCanvas.width, baseCanvas.height);
	base.restore();
	
	base.save();
	base.setTransform(view.zoom, 0, 0, view.zoom, view.x, view.y);
	base.globalAlpha = 0.55;
	base.globalCompositeOperation = "source-over";	
	
	const tmpCtx = tmpCanvas.getContext("2d");
	tmpCtx.globalCompositeOperation = "source-over";
	tmpCtx.clearRect(0, 0, tmpCanvas.width, tmpCanvas.height);
	tmpCtx.drawImage(paintCanvas, 0, 0);
	tmpCtx.globalCompositeOperation = "source-in";
	tmpCtx.fillStyle = "#ff3333";
	tmpCtx.fillRect(0, 0, tmpCanvas.width, tmpCanvas.height);
	
	base.drawImage(tmpCanvas, 0, 0, baseCanvas.width, baseCanvas.height);
	base.restore();
}

function loadMask(baseCanvas, paintCanvas, tmpCanvas, base64) {
    const img = new Image();
    img.onload = () => {
        const ctx = paintCanvas.getContext("2d");
        ctx.clearRect(0, 0, paintCanvas.width, paintCanvas.height);
        ctx.drawImage(img, 0, 0, paintCanvas.width, paintCanvas.height);
        
        const imageData = ctx.getImageData(0, 0, paintCanvas.width, paintCanvas.height);
        const data = imageData.data;
        for (let i = 0; i < data.length; i += 4) {
            const brightness = data[i];
            data[i]     = 255;
            data[i + 1] = 255;
            data[i + 2] = 255;
            data[i + 3] = brightness;
        }
        ctx.putImageData(imageData, 0, 0);
		redraw(baseCanvas, paintCanvas, tmpCanvas);
    };
    img.src = base64.startsWith("data:") ? base64 : `data:image/png;base64,${base64}`;
}

function readStringFromNode(node) {
	let str = "";
	const widget = node.widgets?.find((wg) => wg.name === "base64_string");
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
	set("base64_string", str);
	node.graph?.setDirtyCanvas(true, true);
}