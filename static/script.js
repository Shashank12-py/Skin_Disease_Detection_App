/**
 * ═══════════════════════════════════════════════════════════════════════════
 * SkinScan AI — Frontend Logic
 * Handles upload / camera toggle, drag-and-drop, webcam capture,
 * and asynchronous prediction via the Fetch API.
 * ═══════════════════════════════════════════════════════════════════════════
 */

document.addEventListener('DOMContentLoaded', () => {
  // ── DOM References ──────────────────────────────────────────────────────
  const optUpload = document.getElementById('opt-upload');
  const optCamera = document.getElementById('opt-camera');
  const uploadZone = document.getElementById('upload-zone');
  const cameraZone = document.getElementById('camera-zone');
  const dropArea = document.getElementById('drop-area');
  const fileInput = document.getElementById('file-input');
  const previewContainer = document.getElementById('preview-container');
  const previewImg = document.getElementById('preview-img');
  const removeBtn = document.getElementById('remove-btn');
  const btnUploadSubmit = document.getElementById('btn-upload-submit');

  const cameraFeed = document.getElementById('camera-feed');
  const snapCanvas = document.getElementById('snap-canvas');
  const capturedPreview = document.getElementById('captured-preview');
  const capturedImg = document.getElementById('captured-img');
  const btnCapture = document.getElementById('btn-capture');
  const btnRetake = document.getElementById('btn-retake');
  const btnCameraSubmit = document.getElementById('btn-camera-submit');

  const loadingOverlay = document.getElementById('loading-overlay');
  const errorToast = document.getElementById('error-toast');

  // Prevent errors if not on the input page
  if (!optUpload || !optCamera) return;

  // ── State ───────────────────────────────────────────────────────────────
  let selectedFile = null;   // File object from upload
  let capturedDataURL = null;  // Base64 data-URL from camera
  let cameraStream = null;   // MediaStream reference

  // ══════════════════════════════════════════════════════════════════════════
  //  SECTION 1 — Option Card Toggle
  // ══════════════════════════════════════════════════════════════════════════

  /** Activate the Upload option and hide Camera. */
  function showUpload() {
    optUpload.classList.add('active');
    optCamera.classList.remove('active');
    uploadZone.classList.add('visible');
    cameraZone.classList.remove('visible');
    stopCamera();
  }

  /** Activate the Camera option and hide Upload. */
  function showCamera() {
    optCamera.classList.add('active');
    optUpload.classList.remove('active');
    cameraZone.classList.add('visible');
    uploadZone.classList.remove('visible');
    startCamera();
  }

  optUpload.addEventListener('click', showUpload);
  optCamera.addEventListener('click', showCamera);

  // Keyboard accessibility
  optUpload.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); showUpload(); }
  });
  optCamera.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); showCamera(); }
  });

  // ══════════════════════════════════════════════════════════════════════════
  //  SECTION 2 — File Upload & Drag-and-Drop
  // ══════════════════════════════════════════════════════════════════════════

  /** Open native file picker when the drop area is clicked. */
  dropArea.addEventListener('click', () => fileInput.click());

  /** Handle file selection via the file picker. */
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
      handleFile(fileInput.files[0]);
    }
  });

  // Drag events
  ['dragenter', 'dragover'].forEach(evt =>
    dropArea.addEventListener(evt, (e) => {
      e.preventDefault();
      dropArea.classList.add('drag-over');
    })
  );
  ['dragleave', 'drop'].forEach(evt =>
    dropArea.addEventListener(evt, (e) => {
      e.preventDefault();
      dropArea.classList.remove('drag-over');
    })
  );

  dropArea.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files.length > 0) handleFile(files[0]);
  });

  /**
   * Validate and preview the selected file.
   * @param {File} file
   */
  function handleFile(file) {
    const allowed = ['image/png', 'image/jpeg', 'image/webp', 'image/bmp'];
    if (!allowed.includes(file.type)) {
      showError('Please select a valid image file (PNG, JPG, WEBP, or BMP).');
      return;
    }

    // Size check (16MB max to match backend config)
    if (file.size > 16 * 1024 * 1024) {
      showError('File is too large. Maximum size is 16MB.');
      return;
    }

    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewContainer.classList.add('visible');
      dropArea.style.display = 'none';
      btnUploadSubmit.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  /** Remove the selected file and reset the upload area. */
  removeBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    previewContainer.classList.remove('visible');
    dropArea.style.display = '';
    btnUploadSubmit.disabled = true;
  });

  /** Submit the uploaded image for prediction. */
  btnUploadSubmit.addEventListener('click', () => {
    if (!selectedFile) {
      showError('Please select an image first.');
      return;
    }
    const formData = new FormData();
    formData.append('file', selectedFile);
    sendPrediction(formData);
  });

  // ══════════════════════════════════════════════════════════════════════════
  //  SECTION 3 — Camera Capture
  // ══════════════════════════════════════════════════════════════════════════

  /**
   * Start the webcam stream using the getUserMedia API.
   * Prefers the rear camera on mobile (environment facing).
   */
  async function startCamera() {
    // Reset UI
    capturedDataURL = null;
    capturedPreview.classList.remove('visible');
    btnCapture.style.display = '';
    btnRetake.style.display = 'none';
    btnCameraSubmit.disabled = true;
    document.getElementById('video-wrapper').style.display = '';

    if (cameraStream) return; // Already running

    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      cameraFeed.srcObject = cameraStream;
    } catch (err) {
      console.error('Camera access error:', err);
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        showError('Camera permission denied. Please allow camera access in your browser settings.');
      } else {
        showError('Unable to access your camera. Please check your device or try uploading an image.');
      }
    }
  }

  /** Stop all camera tracks. */
  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach(track => track.stop());
      cameraStream = null;
      cameraFeed.srcObject = null;
    }
  }

  /** Capture a frame from the live video feed. */
  btnCapture.addEventListener('click', () => {
    if (!cameraStream) {
      showError('Camera is not active.');
      return;
    }

    // Draw the current video frame onto the hidden canvas
    snapCanvas.width = cameraFeed.videoWidth;
    snapCanvas.height = cameraFeed.videoHeight;
    const ctx = snapCanvas.getContext('2d');
    ctx.drawImage(cameraFeed, 0, 0);

    // Convert canvas → data URL (Use JPEG for compressed payload size to avoid 413)
    capturedDataURL = snapCanvas.toDataURL('image/jpeg', 0.8);

    // Show captured preview, hide live feed
    capturedImg.src = capturedDataURL;
    capturedPreview.classList.add('visible');
    document.getElementById('video-wrapper').style.display = 'none';
    btnCapture.style.display = 'none';
    btnRetake.style.display = '';
    btnCameraSubmit.disabled = false;

    // Stop camera to free resources
    stopCamera();
  });

  /** Retake: restart the camera and clear captured image. */
  btnRetake.addEventListener('click', () => {
    capturedDataURL = null;
    capturedPreview.classList.remove('visible');
    document.getElementById('video-wrapper').style.display = '';
    btnCapture.style.display = '';
    btnRetake.style.display = 'none';
    btnCameraSubmit.disabled = true;
    startCamera();
  });

  /** Submit the captured image for prediction. */
  btnCameraSubmit.addEventListener('click', () => {
    if (!capturedDataURL) {
      showError('Please capture an image first.');
      return;
    }
    const formData = new FormData();
    formData.append('image_data', capturedDataURL);
    sendPrediction(formData);
  });

  // ══════════════════════════════════════════════════════════════════════════
  //  SECTION 4 — Prediction Request
  // ══════════════════════════════════════════════════════════════════════════

  /**
   * Send the image to the Flask /predict endpoint via Fetch API.
   * On success, store the result in sessionStorage and redirect to result.html.
   * @param {FormData} formData
   */
  async function sendPrediction(formData) {
    showLoading(true);
    try {
      const response = await fetch('/predict', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok || data.error) {
        showError(data.error || 'Something went wrong. Please try again.');
        showLoading(false);
        return;
      }

      // Store result and navigate using sessionStorage so it perfectly loads into the result page
      sessionStorage.setItem('skinScanResult', JSON.stringify(data));
      window.location.href = '/result';
    } catch (err) {
      console.error('Prediction request failed:', err);
      showError('Network error. Please check your connection and try again.');
      showLoading(false);
    }
  }

  // ══════════════════════════════════════════════════════════════════════════
  //  SECTION 5 — UI Helpers
  // ══════════════════════════════════════════════════════════════════════════

  /**
   * Show or hide the full-screen loading overlay.
   * @param {boolean} visible
   */
  function showLoading(visible) {
    if (visible) {
      loadingOverlay.classList.add('visible');
    } else {
      loadingOverlay.classList.remove('visible');
    }
  }

  /**
   * Display an error toast for 4 seconds.
   * @param {string} message
   */
  function showError(message) {
    errorToast.textContent = message;
    errorToast.classList.add('visible');
    clearTimeout(showError._timer);
    showError._timer = setTimeout(() => {
      errorToast.classList.remove('visible');
    }, 4000);
  }
});
