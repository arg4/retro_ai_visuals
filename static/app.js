import { initDeepDreamModule } from "./modules/deepdream.js";
import { initStyleModule } from "./modules/style.js";
import { initFillModule } from "./modules/fill.js";
import { initSeedModule } from "./modules/seed.js";
import { initTranslateModule } from "./modules/translate.js";

const outputPanel = document.getElementById("output-panel");
const outputStatus = document.getElementById("output-status");
const resultImage = document.getElementById("result-image");
const downloadLink = document.getElementById("download-link");

const shared = {
  outputPanel,
  outputStatus,
  resultImage,
  downloadLink,
};

const modules = {
  dream: initDeepDreamModule(shared),
  style: initStyleModule(shared),
  fill: initFillModule(shared),
  seed: initSeedModule(shared),
  translate: initTranslateModule(shared),
};

const tabButtons = Array.from(document.querySelectorAll(".tab-button"));
const modePanels = {
  dream: document.getElementById("mode-dream"),
  style: document.getElementById("mode-style"),
  fill: document.getElementById("mode-fill"),
  seed: document.getElementById("mode-seed"),
  translate: document.getElementById("mode-translate"),
};

function activateMode(mode) {
  for (const [key, panel] of Object.entries(modePanels)) {
    panel.hidden = key !== mode;
  }

  for (const button of tabButtons) {
    button.classList.toggle("active", button.dataset.model === mode);
  }

  for (const [key, module] of Object.entries(modules)) {
    module.setActive(key === mode);
  }
}

for (const button of tabButtons) {
  button.addEventListener("click", () => {
    activateMode(button.dataset.model);
  });
}

activateMode("dream");
