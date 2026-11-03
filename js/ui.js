import { app } from "../../scripts/app.js";

app.registerExtension({
	name: "jans.base64tomask",
	async beforeRegisterNodeDef(nodeType, nodeData, app) {
		if (nodeData.name === "JANS_Base64ToMask") {
			const _onNodeCreated = nodeType.prototype.onNodeCreated;
			nodeType.prototype.onNodeCreated = function () {
				_onNodeCreated?.apply(this, arguments);
				this.setSize([210, 90]);
				this.resizable = true;
			};
		}
	},
});