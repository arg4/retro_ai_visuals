import { createStreamRunner } from "./shared.js";

function getPresetConfig(level) {
  const normalized = Math.min(Math.max(Number(level), 1), 10);
  const t = (normalized - 1) / 9;
  const eased = t ** 2.4;

  const stepsPerOctave = Math.round(20 + eased * 420);
  const stepSize = Number((0.001 + eased * 0.031).toFixed(4));
  const octaves = 1 + Math.round(eased * 6);
  const octaveScale = Number((1.08 + eased * 0.52).toFixed(2));
  const maxDim = Math.round(320 + eased * 704);

  let layers = "mixed3,mixed4";
  let layerCoeffs = "0.75,0.25";
  if (normalized >= 4 && normalized <= 7) {
    layers = "mixed3,mixed5";
    layerCoeffs = "0.6,0.4";
  } else if (normalized >= 8) {
    layers = "mixed2,mixed3,mixed4,mixed5";
    layerCoeffs = "0.12,0.28,0.3,0.3";
  }

  return {
    layers,
    layer_coeffs: layerCoeffs,
    steps_per_octave: String(stepsPerOctave),
    step_size: String(stepSize),
    octaves: String(octaves),
    octave_scale: String(octaveScale),
    max_dim: String(maxDim),
  };
}

export function initDeepDreamModule(shared) {
  const form = document.getElementById("dream-form");
  const statusEl = document.getElementById("dream-status");
  const cancelButton = document.getElementById("dream-cancel");
  const usePreset = document.getElementById("use-preset");
  const presetIntensity = document.getElementById("preset-intensity");
  const presetValue = document.getElementById("preset-value");
  const presetSummary = document.getElementById("preset-summary");
  const manualControls = document.getElementById("manual-controls");

  function updatePresetUI() {
    const level = Number(presetIntensity.value);
    presetValue.textContent = String(level);

    const config = getPresetConfig(level);
    presetSummary.textContent = `Preset applies: ${config.layers} | steps ${config.steps_per_octave} | step size ${config.step_size} | octaves ${config.octaves}`;

    manualControls.disabled = usePreset.checked;
  }

  usePreset.addEventListener("change", updatePresetUI);
  presetIntensity.addEventListener("input", updatePresetUI);
  updatePresetUI();

  return createStreamRunner({
    form,
    statusEl,
    cancelButton,
    outputPanel: shared.outputPanel,
    outputStatus: shared.outputStatus,
    resultImage: shared.resultImage,
    downloadLink: shared.downloadLink,
    endpoint: "/api/dream/stream",
    cancelEndpoint: "/api/dream/cancel",
    fileName: "dream-output.png",
    getFormData() {
      const formData = new FormData(form);
      if (usePreset.checked) {
        const config = getPresetConfig(presetIntensity.value);
        for (const [key, value] of Object.entries(config)) {
          formData.set(key, value);
        }
      }
      return formData;
    },
  });
}
