import { createStreamRunner } from "./shared.js";

export function initSeedModule(shared) {
  const form = document.getElementById("seed-form");
  const statusEl = document.getElementById("seed-status");
  const cancelButton = document.getElementById("seed-cancel");

  return createStreamRunner({
    form,
    statusEl,
    cancelButton,
    outputPanel: shared.outputPanel,
    outputStatus: shared.outputStatus,
    resultImage: shared.resultImage,
    downloadLink: shared.downloadLink,
    endpoint: "/api/seed/stream",
    cancelEndpoint: "/api/seed/cancel",
    fileName: "seed-output.png",
  });
}
