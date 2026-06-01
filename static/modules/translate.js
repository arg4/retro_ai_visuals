import { createStreamRunner } from "./shared.js";

export function initTranslateModule(shared) {
  const form = document.getElementById("translate-form");
  const statusEl = document.getElementById("translate-status");
  const cancelButton = document.getElementById("translate-cancel");

  return createStreamRunner({
    form,
    statusEl,
    cancelButton,
    outputPanel: shared.outputPanel,
    outputStatus: shared.outputStatus,
    resultImage: shared.resultImage,
    downloadLink: shared.downloadLink,
    endpoint: "/api/translate/stream",
    cancelEndpoint: "/api/translate/cancel",
    fileName: "translate-output.png",
  });
}
