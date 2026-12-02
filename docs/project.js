"use strict";

// View boxes select the original published images from the paper's composite figure.
const examples = {
  contentment: { name: "Contentment", probabilities: [0.066, 0.179, 0.433], frames: ["8 105 365 365", "411 105 365 365", "799 105 365 365"] },
  awe: { name: "Awe", probabilities: [0.197, 0.321, 0.445], frames: ["8 593 365 365", "411 593 365 365", "799 593 365 365"] },
  disgust: { name: "Disgust", probabilities: [0.182, 0.329, 0.437], frames: ["2038 87 363 363", "2438 87 363 363", "2831 87 363 363"] },
  fear: { name: "Fear", probabilities: [0.146, 0.347, 0.461], frames: ["2038 597 363 363", "2438 597 363 363", "2831 597 363 363"] }
};
const levels = ["Lower target", "Middle target", "Stronger target"];
const strength = document.getElementById("strength");
const emotionButtons = [...document.querySelectorAll("[data-emotion]")];
let selectedEmotion = "fear";

function renderExample(announce = true) {
  const example = examples[selectedEmotion];
  const level = Number(strength.value);
  const probability = example.probabilities[level].toFixed(3);
  document.getElementById("result-scene").setAttribute("viewBox", example.frames[level]);
  document.getElementById("result-title").textContent = `Published ${example.name} example. ${levels[level]}, target probability ${probability}.`;
  document.getElementById("result-label").textContent = `AffectDelta · ${example.name}`;
  document.getElementById("result-strength").textContent = levels[level];
  document.getElementById("target-value").textContent = `${example.name} probability in the target distribution: ${probability}`;
  strength.setAttribute("aria-valuetext", `${levels[level]}, ${example.name} probability ${probability}`);
  emotionButtons.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.emotion === selectedEmotion)));
  if (announce) document.getElementById("selection-status").textContent = `${example.name}, ${levels[level].toLowerCase()}.`;
}

emotionButtons.forEach(button => button.addEventListener("click", () => {
  selectedEmotion = button.dataset.emotion;
  renderExample();
}));
strength.addEventListener("input", () => renderExample());
renderExample(false);

document.getElementById("copy-citation").addEventListener("click", async () => {
  const code = document.getElementById("bibtex");
  const status = document.getElementById("copy-status");
  try {
    await navigator.clipboard.writeText(code.textContent.trim());
    status.textContent = "BibTeX copied to clipboard.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = "BibTeX selected. Press Ctrl+C or Command+C to copy.";
  }
});
