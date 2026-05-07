/**
 * FaceAPI Demo for Browsers
 */

import * as faceapi from 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/dist/face-api.esm.js';

// Configuration
const modelPath = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
const minScore = 0.2;
const maxResults = 5;

let optionsSSDMobileNet;

// Pretty print JSON
function str(json) {
  let text = '<font color="lightblue">';
  text += json
    ? JSON.stringify(json)
        .replace(/{|}|"|\[|\]/g, '')
        .replace(/,/g, ', ')
    : '';
  text += '</font>';
  return text;
}

// Log helper
function log(...txt) {
  console.log(...txt);

  const div = document.getElementById('log');
  if (div) div.innerHTML += `<br>${txt}`;
}

// Draw detected faces
function drawFaces(canvas, data, fps) {
  const ctx = canvas.getContext('2d');

  if (!ctx || !data) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // FPS Text
  ctx.font = 'small-caps 20px "Segoe UI"';
  ctx.fillStyle = 'white';
  ctx.fillText(`FPS: ${Math.round(fps)}`, 10, 25);

  for (const person of data) {
    const { x, y, width, height } = person.detection.box;

    // Draw Face Box
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'deepskyblue';
    ctx.strokeRect(x, y, width, height);

    // Background Label Box
    ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
    ctx.fillRect(x, y - 90, width, 85);

    // Get dominant expression
    const expression = Object.entries(person.expressions).sort(
      (a, b) => b[1] - a[1]
    );

    // Sadness Detection
    if (person.expressions.sad > 0.1) {
      ctx.fillStyle = 'red';
      ctx.font = 'bold 22px Arial';
      ctx.fillText(
        `Sadness: ${Math.round(person.expressions.sad * 100)}%`,
        x,
        y - 70
      );

      console.log('Sadness detected!');
    }

    // Other Face Details
    ctx.fillStyle = 'lightblue';
    ctx.font = '16px Arial';

    ctx.fillText(
      `Gender: ${Math.round(
        100 * person.genderProbability
      )}% ${person.gender}`,
      x,
      y - 50
    );

    ctx.fillText(
      `Expression: ${Math.round(
        100 * expression[0][1]
      )}% ${expression[0][0]}`,
      x,
      y - 30
    );

    ctx.fillText(
      `Age: ${Math.round(person.age)} years`,
      x,
      y - 10
    );

    // Draw Face Landmarks
    ctx.fillStyle = 'yellow';

    for (const point of person.landmarks.positions) {
      ctx.beginPath();
      ctx.arc(point.x, point.y, 2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

// Video Detection Loop
async function detectVideo(video, canvas) {
  if (!video || video.paused) return false;

  const t0 = performance.now();

  try {
    const result = await faceapi
      .detectAllFaces(video, optionsSSDMobileNet)
      .withFaceLandmarks()
      .withFaceExpressions()
      .withAgeAndGender();

    if (result) {
      const displaySize = {
        width: video.videoWidth,
        height: video.videoHeight,
      };

      faceapi.matchDimensions(canvas, displaySize);

      const resizedResults = faceapi.resizeResults(
        result,
        displaySize
      );

      const fps = 1000 / (performance.now() - t0);

      drawFaces(canvas, resizedResults, fps);
    }
  } catch (err) {
    console.error('Detect Error:', err);
  }

  requestAnimationFrame(() =>
    detectVideo(video, canvas)
  );

  return false;
}

// Setup Camera
async function setupCamera() {
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');

  if (!video || !canvas) return null;

  log('Setting up camera');

  if (!navigator.mediaDevices) {
    log('Camera Error: access not supported');
    return null;
  }

  let stream;

  const constraints = {
    audio: false,
    video: {
      facingMode: 'user',
      resizeMode: 'crop-and-scale',
    },
  };

  if (window.innerWidth > window.innerHeight) {
    constraints.video.width = {
      ideal: window.innerWidth,
    };
  } else {
    constraints.video.height = {
      ideal: window.innerHeight,
    };
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia(
      constraints
    );
  } catch (err) {
    if (
      err.name === 'PermissionDeniedError' ||
      err.name === 'NotAllowedError'
    ) {
      log(
        `Camera Error: permission denied: ${err.message}`
      );
    }

    if (err.name === 'SourceUnavailableError') {
      log(
        `Camera Error: camera unavailable: ${err.message}`
      );
    }

    return null;
  }

  if (!stream) {
    log('Camera Error: stream empty');
    return null;
  }

  video.srcObject = stream;

  const track = stream.getVideoTracks()[0];

  log(`Camera active: ${track.label}`);

  canvas.addEventListener('click', () => {
    if (video.readyState >= 2) {
      if (video.paused) {
        video.play();
        detectVideo(video, canvas);
      } else {
        video.pause();
      }
    }

    log(
      `Camera state: ${
        video.paused ? 'paused' : 'playing'
      }`
    );
  });

  return new Promise((resolve) => {
    video.onloadeddata = async () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      video.play();

      detectVideo(video, canvas);

      resolve(true);
    };
  });
}

// Setup FaceAPI
async function setupFaceAPI() {
  await faceapi.nets.ssdMobilenetv1.load(modelPath);
  await faceapi.nets.ageGenderNet.load(modelPath);
  await faceapi.nets.faceLandmark68Net.load(modelPath);
  await faceapi.nets.faceRecognitionNet.load(modelPath);
  await faceapi.nets.faceExpressionNet.load(modelPath);

  optionsSSDMobileNet =
    new faceapi.SsdMobilenetv1Options({
      minConfidence: minScore,
      maxResults,
    });

  log(
    `Models loaded: ${str(
      faceapi.tf.engine().state.numTensors
    )} tensors`
  );
}

// Main
async function main() {
  log('FaceAPI WebCam Test');

  await faceapi.tf.setBackend('webgl');
  await faceapi.tf.ready();

  // TensorFlow optimizations
  if (
    faceapi.tf?.env().flagRegistry
      .CANVAS2D_WILL_READ_FREQUENTLY
  ) {
    faceapi.tf
      .env()
      .set('CANVAS2D_WILL_READ_FREQUENTLY', true);
  }

  if (
    faceapi.tf?.env().flagRegistry
      .WEBGL_EXP_CONV
  ) {
    faceapi.tf
      .env()
      .set('WEBGL_EXP_CONV', true);
  }

  log(
    `Version: FaceAPI ${str(
      faceapi?.version || '(not loaded)'
    )} TensorFlow/JS ${str(
      faceapi.tf?.version_core || '(not loaded)'
    )} Backend: ${str(
      faceapi.tf?.getBackend() || '(not loaded)'
    )}`
  );

  await setupFaceAPI();
  await setupCamera();
}

// Start App
window.onload = main;