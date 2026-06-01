import { createStreamRunner } from "./shared.js";

export function initStyleModule(shared) {
  const form = document.getElementById("style-form");
  const statusEl = document.getElementById("style-status");
  const cancelButton = document.getElementById("style-cancel");

  return createStreamRunner({
    form,
    statusEl,
    cancelButton,
    outputPanel: shared.outputPanel,
    outputStatus: shared.outputStatus,
    resultImage: shared.resultImage,
    downloadLink: shared.downloadLink,
    endpoint: "/api/style/stream",
    cancelEndpoint: "/api/style/cancel",
    fileName: "style-output.png",
  });
}
