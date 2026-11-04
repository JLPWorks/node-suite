import { app } from "../../scripts/app.js";
import * as Utils from "./utils.js";

const NODE_NAME = "JANS_Base64FromClipboard";

app.registerExtension({
	name: "jans.base64converter",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name !== NODE_NAME) return;

		const _onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function () {
			_onNodeCreated?.apply(this, arguments);
			addButton(this);
		};
	},
});

function addButton(node) {
	const btn = node.addWidget("button", "📋️  Convert to Base64", null, () => {
		convertFromClipboard(node);
	});
	btn.serialize = false;
}

async function convertFromClipboard(node) {
	const blob = await readImage();
	if (!blob) {
		alert("No image found in clipboard.");
		return;
	}
	const base64 = await blobToBase64(blob);
	writeStringToNode(node, base64);
}

async function readImage() {
    const items = await navigator.clipboard.read();
    for (const item of items) {
		const type = item.types.find((t) => t.startsWith("image/"));
		if (type) {
			const blob = await item.getType(type);
			return blob;
		}
    }
}

function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
            const dataUrl = reader.result;
			const base64 = dataUrl.split(",")[1];
            resolve(base64);
        };
        reader.onerror = reject;
        reader.readAsDataURL(blob);
    });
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