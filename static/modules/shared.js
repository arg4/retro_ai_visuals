export function base64ToBlob(base64, mimeType) {
  const byteCharacters = atob(base64);
  const byteNumbers = new Array(byteCharacters.length);
  for (let i = 0; i < byteCharacters.length; i += 1) {
    byteNumbers[i] = byteCharacters.charCodeAt(i);
  }
  const byteArray = new Uint8Array(byteNumbers);
  return new Blob([byteArray], { type: mimeType });
}

export function formatProgress(event) {
  const pct = Math.round((event.progress || 0) * 100);
  const stepPart =
    typeof event.completed_steps === "number" && typeof event.total_steps === "number"
      ? ` - step ${event.completed_steps}/${event.total_steps}`
      : "";
  return `${event.message || "Processing"} (${pct}%)${stepPart}`;
}

export function createStreamRunner({
  form,
  statusEl,
  cancelButton,
  outputPanel,
  outputStatus,
  resultImage,
  downloadLink,
  endpoint,
  cancelEndpoint,
  getFormData,
  fileName,
}) {
  let currentJobId = null;
  let isRunning = false;
  let lastObjectUrl = null;

  function revokeLastObjectUrl() {
    if (lastObjectUrl) {
      URL.revokeObjectURL(lastObjectUrl);
      lastObjectUrl = null;
    }
  }

  async function requestCancelCurrentJob() {
    if (!currentJobId || !isRunning) {
      return;
    }

    cancelButton.disabled = true;
    outputStatus.textContent = "Cancelling job...";
    statusEl.textContent = "Cancelling job...";

    try {
      await fetch(cancelEndpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: currentJobId }),
      });
    } catch (error) {
      outputStatus.textContent = `Cancel request failed: ${error.message}`;
      statusEl.textContent = outputStatus.textContent;
      cancelButton.disabled = false;
    }
  }

  cancelButton.addEventListener("click", requestCancelCurrentJob);

  async function submitHandler(event) {
    event.preventDefault();

    if (isRunning) {
      return;
    }

    statusEl.textContent = "Starting job...";
    outputPanel.hidden = false;
    outputStatus.textContent = "Waiting for first progress update...";
    resultImage.hidden = true;
    downloadLink.hidden = true;
    resultImage.removeAttribute("src");
    downloadLink.removeAttribute("href");
    revokeLastObjectUrl();
    currentJobId = null;
    isRunning = true;
    cancelButton.hidden = false;
    cancelButton.disabled = false;

    const formData = getFormData ? getFormData() : new FormData(form);

    try {
      const response = await fetch(endpoint, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorPayload = await response.json().catch(() => ({ error: "Unknown error" }));
        throw new Error(errorPayload.error || "Request failed");
      }

      if (!response.body) {
        throw new Error("Streaming not supported by this browser");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let gotResult = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.trim()) {
            continue;
          }

          const eventPayload = JSON.parse(line);
          if (eventPayload.type === "job") {
            currentJobId = eventPayload.job_id;
          } else if (eventPayload.type === "progress") {
            outputStatus.textContent = formatProgress(eventPayload);
            statusEl.textContent = outputStatus.textContent;
          } else if (eventPayload.type === "result") {
            const imageBlob = base64ToBlob(eventPayload.image_base64, "image/png");
            const imageUrl = URL.createObjectURL(imageBlob);
            lastObjectUrl = imageUrl;
            resultImage.src = imageUrl;
            resultImage.hidden = false;
            downloadLink.href = imageUrl;
            downloadLink.download = fileName;
            downloadLink.hidden = false;
            gotResult = true;
          } else if (eventPayload.type === "cancelled") {
            outputStatus.textContent = eventPayload.message || "Job cancelled";
            statusEl.textContent = outputStatus.textContent;
            return;
          } else if (eventPayload.type === "error") {
            throw new Error(eventPayload.error || "Job failed");
          }
        }
      }

      if (!gotResult) {
        throw new Error("No result was returned by the server");
      }

      outputStatus.textContent = "Done. Preview ready.";
      statusEl.textContent = "Done. You can preview and download the result.";
    } catch (error) {
      outputStatus.textContent = `Error: ${error.message}`;
      statusEl.textContent = `Error: ${error.message}`;
    } finally {
      isRunning = false;
      currentJobId = null;
      cancelButton.hidden = true;
      cancelButton.disabled = false;
    }
  }

  form.addEventListener("submit", submitHandler);

  return {
    setActive(isActive) {
      if (!isActive) {
        statusEl.textContent = "";
      }
    },
  };
}
