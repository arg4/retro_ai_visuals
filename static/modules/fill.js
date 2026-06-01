import { createStreamRunner } from "./shared.js";

export function initFillModule(shared) {
  const form = document.getElementById("fill-form");
  const statusEl = document.getElementById("fill-status");
  const cancelButton = document.getElementById("fill-cancel");

  return createStreamRunner({
    form,
    statusEl,
    cancelButton,
    outputPanel: shared.outputPanel,
    outputStatus: shared.outputStatus,
    resultImage: shared.resultImage,
    downloadLink: shared.downloadLink,
    endpoint: "/api/fill/stream",
    cancelEndpoint: "/api/fill/cancel",
    fileName: "fill-output.png",
  });
}
