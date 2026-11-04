export function screenToCanvas(e, canvas) {
	const bounds = canvas.getBoundingClientRect();
	return {
		x: (e.clientX - bounds.left) * (canvas.width  / bounds.width),
		y: (e.clientY - bounds.top)  * (canvas.height / bounds.height),
	};
}

export function resolveImageSrc(node) {
  if (node.imgs?.length) return node.imgs[0].src;

  const inputLink = node.inputs?.[0]?.link;
  if (inputLink == null) return null;

  const linkInfo = node.graph?.links?.[inputLink];
  if (!linkInfo) return null;

  const upstream = node.graph._nodes_by_id?.[linkInfo.origin_id];
  if (upstream?.imgs?.length) return upstream.imgs[0].src;

  return null;
}

export function stepDownScale(img, width, height) {
    let cur = img;
    let curW = img.naturalWidth;
    let curH = img.naturalHeight;

    while (curW * 0.5 > width || curH * 0.5 > height) {
        const nextW = Math.max(Math.round(curW * 0.5), width);
        const nextH = Math.max(Math.round(curH * 0.5), height);

        const next = document.createElement("canvas");
        next.width = nextW;
        next.height = nextH;
        next.getContext("2d").drawImage(cur, 0, 0, nextW, nextH);

        cur = next;
        curW = nextW;
        curH = nextH;
    }

    return cur;
}

export function flattenImage(canvas, color = "#000000") {
    const flat = document.createElement("canvas");
    flat.width  = canvas.width;
    flat.height = canvas.height;
    const ctx = flat.getContext("2d");

    ctx.fillStyle = color;
    ctx.fillRect(0, 0, flat.width, flat.height);
    ctx.drawImage(canvas, 0, 0);

    return flat.toDataURL("image/png");
}

export function styleOverlay(el) {
	Object.assign(el.style, {
		position:       "fixed",
		inset:          "0",
		background:     "rgba(0,0,0,0.78)",
		zIndex:         "99999",
		display:        "flex",
		flexDirection:  "column",
		alignItems:     "center",
		justifyContent: "center",
		fontFamily:     "'Segoe UI', system-ui, sans-serif",
		overflow:       "auto",
	});
}

export function stylePanel(el) {
	Object.assign(el.style, {
		background:    "#1c1c1e",
		borderRadius:  "10px",
		padding:       "14px 16px 16px",
		display:       "flex",
		flexDirection: "column",
		gap:           "10px",
		boxShadow:     "0 20px 60px rgba(0,0,0,0.7)",
		maxWidth:      "96vw",
		maxHeight:     "96vh",
		boxSizing:     "border-box",
	});
}

export function styleTitleBar(el) {
	Object.assign(el.style, {
		display:        "flex",
		justifyContent: "space-between",
		alignItems:     "center",
		color:          "#e5e5e7",
		fontSize:       "13px",
		fontWeight:     "600",
		letterSpacing:  "0.02em",
		paddingBottom:  "6px",
		borderBottom:   "1px solid #3a3a3c",
		userSelect:     "none",
	});
}

export function stylePrimaryBtn(btn) {
	Object.assign(btn.style, {
		background:   "#0a84ff",
		color:        "#fff",
		border:       "none",
		borderRadius: "6px",
		padding:      "6px 16px",
		fontSize:     "13px",
		fontWeight:   "600",
		cursor:       "pointer",
		transition:   "background 0.15s",
	});
	btn.onmouseenter = () => (btn.style.background = "#409cff");
	btn.onmouseleave = () => (btn.style.background = "#0a84ff");
}

export function styleSecondaryBtn(btn) {
	Object.assign(btn.style, {
		background:   "#3a3a3c",
		color:        "#e5e5e7",
		border:       "none",
		borderRadius: "6px",
		padding:      "6px 14px",
		fontSize:     "13px",
		fontWeight:   "500",
		cursor:       "pointer",
		transition:   "background 0.15s",
	});
	btn.onmouseenter = () => (btn.style.background = "#48484a");
	btn.onmouseleave = () => (btn.style.background = "#3a3a3c");
}

export function styleSlider(slider) {
	Object.assign(slider.style, {
		appearance:    "none",
		WebkitAppearance: "none",
		width:         "100%",
		height:        "4px",
		borderRadius:  "2px",
		background:    "#3a3a3c",
		outline:       "none",
		cursor:        "pointer",
		accentColor:   "#0a84ff",
	});
}

export function drawPill(ctx, cx, cy, text, pad, h) {
	const tw = ctx.measureText(text).width;
	const pw = tw + pad * 2 + 8;
	
	ctx.fillStyle = "rgba(0,0,0,0.65)";
	ctx.beginPath();
	ctx.roundRect(cx - pw / 2, cy - h / 2, pw, h, 4);
	ctx.fill();	
	
	ctx.fillStyle = "#ffffff";
	ctx.textBaseline = "middle";
	ctx.textAlign = "center";
	ctx.fillText(text, cx, cy);
}