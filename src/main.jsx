import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import ml5 from 'ml5';
import {
  Camera, Check, ChevronRight, Download, RefreshCw, Sparkles,
  TriangleAlert
} from 'lucide-react';
import { extractFaceFeatures, predictExpression, trainClassifier } from './classifier.js';
import {
  appendTrainingExamples, loadTrainingExamples, saveTrainingExamples,
  TRAINING_DATA_STORAGE_KEY
} from './trainingStorage.js';
import './styles.css';

const EMOTIONS = ['angry', 'disgusted', 'excited', 'happy', 'sad', 'scared', 'serious', 'shocked', 'stressed', 'tired'];
const trainingStorageWarningFor = issue => issue === 'cleanup'
  ? 'Expired training measurements could not be deleted. Clear this site’s data in your browser settings.'
  : 'Saved training measurements could not be read. New points may not be available to future participants.';
const EMOTION_META = {
  angry: { prompt: 'Give us your angry face', color: '#a84632', emoji: '↯' },
  awkward: { prompt: 'Show us your awkward face', color: '#76638e', emoji: '⌁' },
  disgusted: { prompt: 'Make your most disgusted face', color: '#617b52', emoji: '◌' },
  excited: { prompt: 'Show us your excited face', color: '#c45d80', emoji: '✦' },
  happy: { prompt: 'Show us your happy face', color: '#a77b19', emoji: '☺' },
  sad: { prompt: 'Show us your sad face', color: '#4f7490', emoji: '☹' },
  scared: { prompt: 'Give us your scared face', color: '#596c9a', emoji: '◉' },
  serious: { prompt: 'Show us your serious face', color: '#454c48', emoji: '—' },
  shocked: { prompt: 'Give us your shocked face', color: '#bf557b', emoji: '!' },
  stressed: { prompt: 'Show us your stressed face', color: '#a5653d', emoji: '×' },
  tired: { prompt: 'Make your tired face', color: '#79835b', emoji: 'z' }
};

const MEME_FILES = {
  angry: ['angry-01.jpeg', 'angry-02.png'],
  awkward: ['awkward.jpg'],
  disgusted: ['disgusted-01.jpg', 'disgusted-02.jpeg'],
  excited: ['excited-wow.svg', 'excited-stars.svg'],
  happy: ['happy-01.jpg', 'happy-02.jpeg'],
  sad: ['sad-01.webp', 'sad-02.jpeg'],
  scared: ['scared-01.png', 'scared-02.jpg', 'scared-03.jpg'],
  serious: ['serious-01.jpg', 'serious-02.png'],
  shocked: ['shocked-01.jpg', 'shocked-02.jpeg', 'shocked-03.jpg'],
  stressed: ['stressed-01.jpg', 'stressed-02.jpg'],
  tired: ['tired-01.jpeg', 'tired-02.gif', 'tired-03.jpeg']
};
const MEME_BASE = `${import.meta.env.BASE_URL}memeimages/`;
const EXCITED_MEME_BASE = `${import.meta.env.BASE_URL}memes/`;
const TRAINING_COUNT = 4;
const MEME_COUNT = 4;
const PREDICTION_WINDOW_MS = 700;
const PREDICTION_HOLD_MS = 300;
const PREDICTION_SAMPLE_INTERVAL_MS = 100;
const JOURNEY_STAGES = ['Consent', 'Train the model', 'Try the meme booth', 'Download'];

const waitForVideoFrame = video => {
  if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener('loadeddata', check);
      video.removeEventListener('playing', check);
      video.removeEventListener('resize', check);
    };
    const check = () => {
      if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
      cleanup();
      resolve();
    };
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error('Webcam did not produce a video frame'));
    }, 10000);
    video.addEventListener('loadeddata', check);
    video.addEventListener('playing', check);
    video.addEventListener('resize', check);
    check();
  });
};

const selectMeme = (emotion) => {
  const files = MEME_FILES[emotion] || [];
  if (!files.length) return '';
  const file = files[Math.floor(Math.random() * files.length)];
  const base = emotion === 'excited' ? EXCITED_MEME_BASE : MEME_BASE;
  return `${base}${encodeURIComponent(file).replace(/%2F/g, '/')}`;
};

const downloadStrip = (photos, includeMemes = true) => {
  const canvas = document.createElement('canvas');
  const margin = 24;
  const gap = 12;
  const width = includeMemes ? 680 : 460;
  const photoWidth = includeMemes ? (width - margin * 2 - gap) / 2 : width - margin * 2;
  const photoHeight = photoWidth * 3 / 4;
  const rowHeight = Math.ceil(photoHeight + 40);
  canvas.width = width;
  canvas.height = rowHeight * photos.length + 80;
  const context = canvas.getContext('2d');
  context.fillStyle = '#fffefa';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = '#b8b5a9';
  context.lineWidth = 3;
  context.strokeRect(9, 9, canvas.width - 18, canvas.height - 18);
  context.fillStyle = '#282d29';
  context.font = '700 28px Georgia, serif';
  context.textAlign = 'center';
  context.fillText('Purrception', width / 2, 44);
  let loaded = 0;
  const expectedImages = includeMemes ? photos.length * 2 : photos.length;
  photos.forEach((item, index) => {
    const draw = (source, x, y) => {
      const image = new Image();
      image.onload = () => {
        context.drawImage(image, x, y, photoWidth, photoHeight);
        loaded += 1;
        if (loaded === expectedImages) {
          const link = document.createElement('a');
          link.download = includeMemes ? 'purrception-meme-strip.png' : 'purrception-training-strip.png';
          link.href = canvas.toDataURL('image/png');
          link.click();
        }
      };
      image.src = source;
    };
    const y = 58 + index * rowHeight;
    const photoX = margin;
    draw(item.photo, photoX, y);
    if (includeMemes) draw(item.meme, photoX + photoWidth + gap, y);
    context.fillStyle = '#565f57';
    context.font = '600 14px ui-monospace, monospace';
    context.textAlign = 'left';
    context.fillText(`${index + 1}  ${item.label.toUpperCase()}`, photoX, y + photoHeight + 22);
    if (includeMemes) {
      context.textAlign = 'right';
      context.fillText(`${item.label.toUpperCase()} MEME`, width - margin, y + photoHeight + 22);
    }
  });
};

function CatDoodle({ className = '' }) {
  const catId = useId().replace(/:/g, '');
  const catPath = 'M61 249c-13 0-21-9-24-22-5-20-4-47 5-67-11-10-17-26-17-42 0-23 13-40 32-49l13-42c2-13 12-14 19-2l22 30c13-5 30-6 43 0l25-29c7-10 17-7 18 5l6 42c12 13 18 30 18 50 0 21-7 39-16 54 12 17 20 38 21 54 0 12-8 19-21 19h-66c-12 0-19-8-15-20 5-17 18-36 28-55-12 19-24 45-35 63-5 9-13 11-23 11Z';
  const tailPath = 'M198 228c18 4 31-1 35-13 4-13-4-25 2-38 5-13 17-17 26-10 9 7 9 22 5 36-7 23-22 39-41 45-12 4-25 1-32-7Z';
  return <svg className={`cat-doodle ${className}`} viewBox="0 0 270 265" aria-hidden="true" focusable="false">
    <defs>
      <clipPath id={`${catId}-cat`}><path d={catPath} /></clipPath>
      <clipPath id={`${catId}-tail`}><path d={tailPath} /></clipPath>
    </defs>
    <ellipse className="cat-shadow" cx="128" cy="252" rx="111" ry="8" />
    <path className="cat-tail" d={tailPath} />
    <path className="cat-tail-band" clipPath={`url(#${catId}-tail)`} d="M220 228c14-5 20-15 17-26-2-8-4-15-1-23m18 50c9-10 15-22 17-36" />
    <path className="cat-silhouette" d={catPath} />
    <path className="cat-patch-orange" clipPath={`url(#${catId}-cat)`} d="M111 56c15-6 29-4 43 1l24-28c7-9 14-8 15 4l6 43c13 14 18 31 18 51 0 20-7 38-17 53 12 17 19 37 20 54 0 10-7 15-18 15-13 0-21-7-27-19-7-14-4-27 4-41 10-17 14-35 5-50-9-15-25-20-45-24-19-4-30-15-31-31-2-12 0-21 3-28Z" />
    <path className="cat-patch-orange" clipPath={`url(#${catId}-cat)`} d="M82 64c12-6 24-8 38-5-8 12-20 18-38 17-5-3-5-8 0-12Z" />
    <path className="cat-patch-cream" clipPath={`url(#${catId}-cat)`} d="M142 218c15 0 26 9 34 21-13 9-29 11-45 5 8-7 12-15 11-26Z" />
    <path className="cat-ear-inner" d="m75 41 7-22 19 27Z" />
    <path className="cat-ear-inner" d="m169 47 18-22 5 34Z" />
    <path className="cat-leg-line" d="M103 175c-8 23-12 49-18 70m72-69c-13 22-25 47-37 70" />
    <circle className="cat-eye" cx="72" cy="99" r="8" />
    <circle className="cat-eye" cx="153" cy="99" r="8" />
    <path className="cat-nose" d="m108 111 6-4 6 4-6 6Z" />
    <path className="cat-mouth" d="M114 117v8m0 0c-8 10-17 8-22 0m22 0c8 10 17 8 22 0" />
    <path className="cat-whiskers" d="m53 111-24-5m24 14-25 1m126-8 24 2m-24 9 24 7" />
    <path className="cat-outline" d={catPath} />
  </svg>;
}

function App() {
  const [initialTrainingStorage] = useState(() => loadTrainingExamples(EMOTIONS));
  const [booth, setBooth] = useState('training');
  const [screen, setScreen] = useState('intro');
  const [selectedEmotions, setSelectedEmotions] = useState([]);
  const [trainingPhotos, setTrainingPhotos] = useState([]);
  const [memePhotos, setMemePhotos] = useState([]);
  const [cameraState, setCameraState] = useState('idle');
  const [cameraError, setCameraError] = useState('');
  const [countdown, setCountdown] = useState(null);
  const [flash, setFlash] = useState(false);
  const [captureBusy, setCaptureBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [memeNotice, setMemeNotice] = useState('');
  const [stripReady, setStripReady] = useState(false);
  const [evaluations, setEvaluations] = useState([]);
  const [evaluationIndex, setEvaluationIndex] = useState(0);
  const [trainingData, setTrainingData] = useState(initialTrainingStorage.examples);
  const [trainingStorageWarning, setTrainingStorageWarning] = useState(() => (
    initialTrainingStorage.error ? trainingStorageWarningFor(initialTrainingStorage.issue) : ''
  ));
  const [classifierReady, setClassifierReady] = useState(false);
  const [hasConsent, setHasConsent] = useState(false);
  const [faceMeshReady, setFaceMeshReady] = useState(false);
  const [faceDetected, setFaceDetected] = useState(false);
  const [trainingCaptureStatus, setTrainingCaptureStatus] = useState('ready');
  const [currentFeatures, setCurrentFeatures] = useState(null);
  const [rawPrediction, setRawPrediction] = useState(null);
  const [predictionStatus, setPredictionStatus] = useState('waiting');
  const [currentPredictedEmotion, setCurrentPredictedEmotion] = useState(null);
  const [currentDisplayedMeme, setCurrentDisplayedMeme] = useState('');
  const [loadedMeme, setLoadedMeme] = useState('');
  const [predictionHistory, setPredictionHistory] = useState([]);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const faceMeshRef = useRef(null);
  const trackedVideoRef = useRef(null);
  const countdownRef = useRef(null);
  const collectingRef = useRef(false);
  const collectingModeRef = useRef(null);
  const faceMeshLoadingRef = useRef(false);
  const faceMeshInitializationRef = useRef(0);
  const trainingSampleBufferRef = useRef([]);
  const lastSampleTimeRef = useRef(0);
  const currentFeaturesRef = useRef(null);
  const faceDetectedRef = useRef(false);
  const classifierRef = useRef(null);
  const screenRef = useRef(screen);
  const rawPredictionRef = useRef(null);
  const predictionStatusRef = useRef('waiting');
  const currentPredictedEmotionRef = useRef(null);
  const currentDisplayedMemeRef = useRef('');
  const predictionHistoryRef = useRef([]);
  const predictionCandidateRef = useRef(null);
  const captureInProgressRef = useRef(false);
  screenRef.current = screen;

  const trainingIndex = trainingPhotos.length;
  const currentEmotion = selectedEmotions[trainingIndex];
  const totalTraining = trainingPhotos.length;
  const modelReady = classifierReady;
  const availableEmotions = classifierRef.current?.classes.map(item => item.label) || [];
  const persistTrainingData = useCallback(examples => {
    try {
      saveTrainingExamples(examples);
      setTrainingStorageWarning('');
    } catch (error) {
      console.error('Could not save training measurements to browser storage.', error);
      setTrainingStorageWarning('Training measurements could not be saved to this browser and may be lost after this page closes.');
    }
  }, []);
  const clearLivePrediction = useCallback(() => {
    if (!rawPredictionRef.current
      && !currentPredictedEmotionRef.current
      && !currentDisplayedMemeRef.current
      && !predictionHistoryRef.current.length
      && predictionStatusRef.current === 'waiting') return;
    rawPredictionRef.current = null;
    predictionStatusRef.current = 'waiting';
    currentPredictedEmotionRef.current = null;
    currentDisplayedMemeRef.current = '';
    predictionHistoryRef.current = [];
    predictionCandidateRef.current = null;
    setRawPrediction(null);
    setPredictionStatus('waiting');
    setCurrentPredictedEmotion(null);
    setCurrentDisplayedMeme('');
    setLoadedMeme('');
    setPredictionHistory([]);
  }, []);
  const sessionData = useMemo(() => ({
    selectedTrainingEmotions: selectedEmotions,
    trainingPhotos: trainingPhotos.map(({ photo, label }) => ({ photo, label })),
    memeBoothResults: memePhotos.map((item, index) => ({
      participantPhoto: item.photo,
      predictedEmotion: item.label,
      memeImage: item.meme,
      participantAgreed: evaluations[index]?.accurate ?? null
    })),
    agreementCount: evaluations.filter(item => item.accurate).length,
    agreementPercentage: evaluations.length ? Math.round((evaluations.filter(item => item.accurate).length / evaluations.length) * 100) : 0,
    finalReflection: ''
  }), [selectedEmotions, trainingPhotos, memePhotos, evaluations]);

  const attachStream = useCallback(async () => {
    if (!streamRef.current || !videoRef.current) return;
    if (videoRef.current.srcObject !== streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
    if (videoRef.current.paused) {
      await videoRef.current.play().catch(() => {});
    }
  }, []);

  const startCamera = useCallback(async () => {
    if (!hasConsent) return false;
    if (streamRef.current) {
      await attachStream();
      setCameraState('ready');
      return true;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraState('error');
      setCameraError('This browser does not support webcam access.');
      return false;
    }
    setCameraState('loading');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 720, height: 540, facingMode: 'user' },
        audio: false
      });
      if (!hasConsent || (screenRef.current !== 'training' && screenRef.current !== 'meme')) {
        stream.getTracks().forEach(track => track.stop());
        setCameraState('idle');
        return false;
      }
      streamRef.current = stream;
      await attachStream();
      setCameraState('ready');
      return true;
    } catch (error) {
      if (screenRef.current !== 'training' && screenRef.current !== 'meme') {
        setCameraState('idle');
        return false;
      }
      setCameraState('error');
      setCameraError(error.name === 'NotAllowedError'
        ? 'Camera access was blocked. Allow it in your browser settings, then try again.'
        : 'We could not start the camera. Check that another app is using it.');
      return false;
    }
  }, [attachStream, hasConsent]);

  const stopFaceTracking = useCallback(() => {
    if (faceMeshRef.current?.detectStop) faceMeshRef.current.detectStop();
  }, []);

  const stopCamera = useCallback(() => {
    faceMeshInitializationRef.current += 1;
    faceMeshLoadingRef.current = false;
    collectingRef.current = false;
    collectingModeRef.current = null;
    trainingSampleBufferRef.current = [];
    clearInterval(countdownRef.current);
    countdownRef.current = null;
    stopFaceTracking();
    faceMeshRef.current?.dispose?.();
    faceMeshRef.current = null;
    trackedVideoRef.current = null;
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
    faceDetectedRef.current = false;
    currentFeaturesRef.current = null;
    setCameraState('idle');
    setCameraError('');
    setCountdown(null);
    setCaptureBusy(false);
    setFaceMeshReady(false);
    setFaceDetected(false);
    setCurrentFeatures(null);
    clearLivePrediction();
  }, [clearLivePrediction, stopFaceTracking]);

  useEffect(() => {
    return () => {
      faceMeshInitializationRef.current += 1;
      stopFaceTracking();
      faceMeshRef.current?.dispose?.();
      streamRef.current?.getTracks().forEach(track => track.stop());
      clearInterval(countdownRef.current);
    };
  }, [stopFaceTracking]);

  useEffect(() => {
    const cameraScreen = hasConsent && (screen === 'training' || screen === 'meme');
    if (cameraScreen) {
      if (cameraState === 'idle') startCamera();
      return;
    }
    if (streamRef.current || faceMeshRef.current) stopCamera();
  }, [cameraState, hasConsent, screen, startCamera, stopCamera]);

  useEffect(() => { attachStream(); }, [booth, screen, attachStream]);

  const getCurrentFaceFeatures = useCallback(() => currentFeaturesRef.current, []);

  const startFaceTracking = useCallback((video = videoRef.current) => {
    if (!faceMeshRef.current || !video) return;
    if (typeof faceMeshRef.current.detectStart !== 'function') return;
    if (trackedVideoRef.current === video && faceMeshRef.current.detecting) return;
    faceMeshRef.current.detectStart(video, results => {
      const face = results?.[0];
      const features = face ? extractFaceFeatures(face) : null;
      const hasValidFace = Boolean(features);
      faceDetectedRef.current = hasValidFace;
      setFaceDetected(hasValidFace);
      currentFeaturesRef.current = features;
      if (!features) {
        setCurrentFeatures(null);
        if (screenRef.current === 'meme') clearLivePrediction();
        return;
      }

      const now = performance.now();
      if (now - lastSampleTimeRef.current < PREDICTION_SAMPLE_INTERVAL_MS) return;
      lastSampleTimeRef.current = now;
      setCurrentFeatures(features);

      if (screenRef.current === 'meme' && classifierRef.current) {
        const prediction = predictExpression(features, classifierRef.current);
        const label = prediction.label;
        rawPredictionRef.current = label;
        setRawPrediction(label);
        predictionStatusRef.current = prediction.state;
        setPredictionStatus(prediction.state);
        if (label) {
          const history = predictionHistoryRef.current
            .filter(sample => now - sample.timestamp <= PREDICTION_WINDOW_MS);
          history.push({ label, timestamp: now });
          predictionHistoryRef.current = history;
          setPredictionHistory(history.map(sample => sample.label));

          const counts = history.reduce((totals, sample) => {
            totals[sample.label] = (totals[sample.label] || 0) + 1;
            return totals;
          }, {});
          const dominant = Object.entries(counts)
            .sort((left, right) => right[1] - left[1])[0];
          const isDominant = history.length >= 3 && dominant[1] / history.length >= 0.6;
          if (!isDominant) {
            predictionCandidateRef.current = null;
          } else if (predictionCandidateRef.current?.label !== dominant[0]) {
            predictionCandidateRef.current = { label: dominant[0], since: now };
          } else if (now - predictionCandidateRef.current.since >= PREDICTION_HOLD_MS
            && currentPredictedEmotionRef.current !== dominant[0]) {
            const meme = selectMeme(dominant[0]);
            currentPredictedEmotionRef.current = dominant[0];
            currentDisplayedMemeRef.current = meme;
            setCurrentPredictedEmotion(dominant[0]);
            setCurrentDisplayedMeme(meme);
            setLoadedMeme('');
            setMemeNotice('');
          }
        } else {
          const hadPredictionHistory = predictionHistoryRef.current.length > 0;
          predictionHistoryRef.current = [];
          predictionCandidateRef.current = null;
          if (hadPredictionHistory) setPredictionHistory([]);
          if (currentPredictedEmotionRef.current || currentDisplayedMemeRef.current) {
            currentPredictedEmotionRef.current = null;
            currentDisplayedMemeRef.current = '';
            setCurrentPredictedEmotion(null);
            setCurrentDisplayedMeme('');
            setLoadedMeme('');
          }
        }
      }

      if (!collectingRef.current) return;
      if (collectingModeRef.current === 'training') {
        trainingSampleBufferRef.current.push(features);
      }
    });
    trackedVideoRef.current = video;
  }, [clearLivePrediction]);

  const initializeFaceMesh = useCallback(async () => {
    if (faceMeshRef.current || faceMeshLoadingRef.current || !videoRef.current) return;
    faceMeshLoadingRef.current = true;
    const video = videoRef.current;
    const initializationId = ++faceMeshInitializationRef.current;
    try {
      await attachStream();
      await waitForVideoFrame(video);
      try {
        const webglReady = await ml5.tf.setBackend('webgl');
        if (!webglReady) throw new Error('WebGL backend unavailable');
      } catch (error) {
        console.warn('WebGL unavailable for FaceMesh; falling back to CPU.', error);
        const cpuReady = await ml5.tf.setBackend('cpu');
        if (!cpuReady) throw new Error('No TensorFlow.js backend is available');
      }
      const options = {
        runtime: 'mediapipe',
        maxFaces: 1,
        refineLandmarks: true,
        flipHorizontal: true
      };
      const model = ml5.faceMesh(options);
      await model.ready;
      if (initializationId !== faceMeshInitializationRef.current
        || videoRef.current !== video
        || (screenRef.current !== 'training' && screenRef.current !== 'meme')) {
        model.dispose?.();
        return;
      }
      faceMeshRef.current = model;
      startFaceTracking(video);
      setFaceMeshReady(true);
    } catch (error) {
      if (initializationId !== faceMeshInitializationRef.current) return;
      console.error('FaceMesh initialization failed:', error);
      setNotice('Face tracking could not start. Refresh the page and try again.');
    } finally {
      if (initializationId === faceMeshInitializationRef.current) {
        faceMeshLoadingRef.current = false;
      }
    }
  }, [attachStream, startFaceTracking]);

  useEffect(() => {
    if (!hasConsent || cameraState !== 'ready' || (screen !== 'training' && screen !== 'meme')) return;
    const video = videoRef.current;
    if (!video) return;
    if (!faceMeshRef.current) {
      initializeFaceMesh();
      return;
    }
    if (trackedVideoRef.current === video && faceMeshRef.current.detecting) return;

    let cancelled = false;
    setFaceMeshReady(false);
    faceDetectedRef.current = false;
    setFaceDetected(false);
    currentFeaturesRef.current = null;
    setCurrentFeatures(null);
    clearLivePrediction();
    const reconnectTracking = async () => {
      try {
        await attachStream();
        await waitForVideoFrame(video);
        if (cancelled || videoRef.current !== video) return;
        startFaceTracking(video);
        setFaceMeshReady(true);
      } catch (error) {
        console.error('FaceMesh video reconnection failed:', error);
        if (screenRef.current === 'meme') {
          setMemeNotice('Face tracking could not reconnect. Please return to the Meme Booth and try again.');
        } else {
          setNotice('Face tracking could not reconnect. Please try again.');
        }
      }
    };
    reconnectTracking();
    return () => { cancelled = true; };
  }, [attachStream, cameraState, clearLivePrediction, hasConsent, initializeFaceMesh, screen, startFaceTracking]);

  const captureDataUrl = () => {
    const video = videoRef.current;
    const canvas = document.createElement('canvas');
    const sourceWidth = video.videoWidth || 720;
    const sourceHeight = video.videoHeight || 540;
    const targetAspect = 4 / 3;
    let cropX = 0;
    let cropY = 0;
    let cropWidth = sourceWidth;
    let cropHeight = sourceHeight;
    if (sourceWidth / sourceHeight > targetAspect) {
      cropWidth = sourceHeight * targetAspect;
      cropX = (sourceWidth - cropWidth) / 2;
    } else {
      cropHeight = sourceWidth / targetAspect;
      cropY = (sourceHeight - cropHeight) / 2;
    }
    canvas.width = 720;
    canvas.height = 540;
    const context = canvas.getContext('2d');
    context.translate(canvas.width, 0);
    context.scale(-1, 1);
    context.drawImage(video, cropX, cropY, cropWidth, cropHeight, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.9);
  };

  const runCountdown = useCallback(async (onCapture) => {
    if (!hasConsent) return;
    if (captureBusy) return;
    if (!faceMeshReady) {
      setNotice('Facial tracking is still starting. Try again in a moment.');
      return;
    }
    if (!(await startCamera()) || !videoRef.current?.videoWidth) {
      setNotice('The camera is not ready yet. Allow camera access and try again.');
      return;
    }
    setCaptureBusy(true);
    setNotice('');
    collectingRef.current = false;
    collectingModeRef.current = 'training';
    trainingSampleBufferRef.current = [];
    setTrainingCaptureStatus('ready');
    setCountdown(3);
    let remaining = 3;
    countdownRef.current = setInterval(() => {
      remaining -= 1;
      // Start collecting facial features during the final 2 seconds.
      if (remaining === 2) {
        collectingRef.current = true;
        setTrainingCaptureStatus('capturing');
      }
      if (remaining <= 0) {
        clearInterval(countdownRef.current);
        collectingRef.current = false;
        setCountdown(null);
        setFlash(true);
        window.setTimeout(() => setFlash(false), 180);
        onCapture();
      } else setCountdown(remaining);
    }, 1000);
  }, [booth, captureBusy, faceMeshReady, hasConsent, startCamera]);

  const captureTraining = async () => {
    if (!hasConsent) return;
    try {
      const photo = captureDataUrl();
      const samples = [...trainingSampleBufferRef.current];
      if (!samples.length) {
        setNotice('No face detected. Let’s try that one again.');
        setTrainingCaptureStatus('ready');
        setCaptureBusy(false);
        return;
      }
      const capturedAt = Date.now();
      const sessionId = window.crypto?.randomUUID
        ? window.crypto.randomUUID()
        : `${capturedAt}-${Math.random().toString(36).slice(2)}`;
      const rows = samples.map(features => ({
        label: currentEmotion,
        features,
        capturedAt,
        sessionId
      }));
      const latestTrainingStorage = loadTrainingExamples(EMOTIONS);
      if (latestTrainingStorage.error) {
        console.error('Could not reload cumulative training measurements before appending.', latestTrainingStorage.error);
        setTrainingStorageWarning(trainingStorageWarningFor(latestTrainingStorage.issue));
      }
      const existingExamples = latestTrainingStorage.issue === 'read'
        ? trainingData
        : latestTrainingStorage.examples;
      const nextTrainingData = appendTrainingExamples(
        existingExamples,
        rows,
        EMOTIONS,
        capturedAt
      );
      setTrainingData(nextTrainingData);
      persistTrainingData(nextTrainingData);
      setTrainingPhotos(current => [...current, { photo, label: currentEmotion }]);
      setTrainingCaptureStatus('complete');
      trainingSampleBufferRef.current = [];
      if (trainingPhotos.length + 1 >= selectedEmotions.length) {
        setNotice('Your selected training photos are ready. Your examples are saved with this browser’s shared training data.');
        setScreen('trainingComplete');
      }
    } catch {
      setNotice('This photo could not be captured. Keep your face in frame and try again.');
      setTrainingCaptureStatus('ready');
    } finally {
      setCaptureBusy(false);
    }
  };

  useEffect(() => {
    const classifier = trainClassifier(trainingData);
    classifierRef.current = classifier;
    setClassifierReady(Boolean(classifier));
  }, [trainingData]);

  useEffect(() => {
    if (initialTrainingStorage.error) {
      console.error('Could not load saved training measurements from browser storage.', initialTrainingStorage.error);
    }
  }, [initialTrainingStorage]);

  useEffect(() => {
    const trainingCounts = EMOTIONS.map(emotion => {
      const examples = trainingData.filter(example => example.label === emotion);
      const sessions = new Set(examples.map(example => example.sessionId || example.capturedAt));
      const status = examples.length ? 'UNLOCKED' : 'LOCKED';
      return {
        emotion,
        examples: examples.length,
        sessions: sessions.size,
        status
      };
    });
    const globalTrainingStatus = trainingCounts.map(({ emotion, examples, sessions, status }) => (
      `${emotion[0].toUpperCase()}${emotion.slice(1)}: ${status} - ${sessions} training sessions - ${examples} samples`
    ));
    const totalSessions = trainingCounts.reduce((total, item) => total + item.sessions, 0);
    console.info(
      `GLOBAL TRAINING STATUS\n${globalTrainingStatus.join('\n')}\nTotal training sessions: ${totalSessions}\nTotal samples available to Meme Booth: ${trainingData.length}`
    );
  }, [trainingData]);

  useEffect(() => {
    const handleStorage = event => {
      if (event.key !== TRAINING_DATA_STORAGE_KEY && event.key !== null) return;
      const result = loadTrainingExamples(EMOTIONS);
      if (result.error) {
        console.error('Could not sync saved training measurements from browser storage.', result.error);
        setTrainingStorageWarning(trainingStorageWarningFor(result.issue));
        return;
      }
      setTrainingData(result.examples);
      setTrainingStorageWarning('');
    };
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, []);

  const finishMemeCapture = (label, meme) => {
    try {
      const item = {
        photo: captureDataUrl(),
        label,
        meme
      };
      const nextPhotos = [...memePhotos, item];
      setMemePhotos(nextPhotos);
      setMemeNotice(`Saved: AI read your expression as ${label}.`);
      clearLivePrediction();
      if (nextPhotos.length >= MEME_COUNT) {
        setStripReady(true);
        setEvaluations(nextPhotos.map(photo => ({ ...photo, accurate: null })));
        setEvaluationIndex(0);
        setScreen('evaluate');
      }
    } catch (error) {
      console.error('Meme photo capture failed:', error);
      setMemeNotice('This photo could not be captured. Keep your face in frame and try again.');
    } finally {
      window.setTimeout(() => {
        captureInProgressRef.current = false;
        setCaptureBusy(false);
      }, 250);
    }
  };

  const captureMeme = () => {
    if (!hasConsent) return;
    if (captureInProgressRef.current || captureBusy) return;
    const label = currentPredictedEmotionRef.current;
    const meme = currentDisplayedMemeRef.current;
    if (!faceDetectedRef.current || !label || !meme) {
      setMemeNotice(predictionStatusRef.current === 'uncertain'
        ? 'The model is uncertain. Try a clearer expression before taking a photo.'
        : 'Move into frame and wait for a stable expression reading before taking a photo.');
      return;
    }
    if (loadedMeme !== meme) {
      setMemeNotice('Your matching meme is still loading. Try again in a moment.');
      return;
    }

    captureInProgressRef.current = true;
    setCaptureBusy(true);
    setMemeNotice('Hold your pose — capturing in 3 seconds.');
    setCountdown(3);
    let remaining = 3;
    countdownRef.current = window.setInterval(() => {
      remaining -= 1;
      if (remaining <= 0) {
        clearInterval(countdownRef.current);
        countdownRef.current = null;
        setCountdown(null);
        setFlash(true);
        window.setTimeout(() => setFlash(false), 180);
        finishMemeCapture(label, meme);
      } else {
        setCountdown(remaining);
      }
    }, 1000);
  };

  const handleLiveMemeLoad = useCallback(source => {
    if (currentDisplayedMemeRef.current === source) setLoadedMeme(source);
  }, []);

  const handleLiveMemeError = useCallback(() => {
    setLoadedMeme('');
    setMemeNotice('The matching cat meme could not be loaded. Please try again.');
  }, []);

  const toggleEmotion = (emotion) => {
    setSelectedEmotions(current => current.includes(emotion)
      ? current.filter(item => item !== emotion)
      : current.length < TRAINING_COUNT ? [...current, emotion] : current);
  };

  const enterMemeBooth = () => {
    if (!modelReady) return;
    setBooth('meme');
    setMemePhotos([]);
    setStripReady(false);
    setMemeNotice('');
    clearLivePrediction();
    setScreen('memeIntro');
  };

  const recordEvaluation = (accurate) => {
    setEvaluations(current => current.map((item, index) => index === evaluationIndex ? { ...item, accurate } : item));
    if (evaluationIndex + 1 >= MEME_COUNT) setScreen('results');
    else setEvaluationIndex(index => index + 1);
  };

  const reset = () => {
    stopCamera();
    setHasConsent(false);
    setBooth('training');
    setScreen('intro');
    setSelectedEmotions([]);
    setTrainingPhotos([]);
    setTrainingCaptureStatus('ready');
    setMemePhotos([]);
    setStripReady(false);
    setMemeNotice('');
    captureInProgressRef.current = false;
    setEvaluations([]);
    setEvaluationIndex(0);
    setNotice('');
    setMemeNotice('');
  };

  const journeyStage = ['intro', 'instructions', 'consent', 'declined'].includes(screen) ? 0
    : ['selection', 'trainingIntro', 'training', 'trainingComplete'].includes(screen) ? 1
      : ['memeIntro', 'meme'].includes(screen) ? 2 : 3;

  return <main className={`app-shell ${booth === 'meme' ? 'meme-mode' : ''}`}>
    <JourneyProgress currentStage={journeyStage} trainingDataCount={trainingData.length} />
    {trainingStorageWarning && <p className="storage-warning" role="alert">{trainingStorageWarning}</p>}
    {screen === 'intro' && <IntroScreen onStart={() => setScreen('instructions')} />}
    {screen === 'instructions' && <HowItWorksScreen
      onContinue={() => setScreen('consent')}
    />}
    {screen === 'consent' && <ConsentScreen
      onAgree={() => { setHasConsent(true); setScreen('selection'); }}
      onExit={() => { setHasConsent(false); setScreen('declined'); }}
    />}
    {screen === 'declined' && <DeclinedScreen onReturn={() => setScreen('intro')} />}
    {screen === 'selection' && <TrainingSelection
      {...{ selectedEmotions, toggleEmotion }}
      canUseModel={modelReady}
      onContinue={() => setScreen('trainingIntro')}
      onEnterMemeBooth={enterMemeBooth}
    />}
    {screen === 'trainingIntro' && <InstructionScreen
      eyebrow="stage two / train the model"
      heading="Train the model"
      text="The model learns from live facial measurements. Examples are saved in this browser’s shared dataset and can train future participants’ sessions."
      steps={[
        'Follow each prompt and hold the expression shown.',
        'Capture starts at 2; keep holding until it finishes.',
        'Measurements train the model. A separate photo is saved for your strip.'
      ]}
      button="I’m ready — start training"
      onClick={() => setScreen('training')}
    />}
    {screen === 'training' && <TrainingBooth {...{
      selectedEmotions, toggleEmotion, currentEmotion, trainingIndex, trainingPhotos,
      captureTraining, runCountdown, captureBusy, countdown, flash, cameraState,
      cameraError, startCamera, videoRef, enterMemeBooth, notice, modelReady,
      faceMeshReady, trainingCaptureStatus, reset
    }} />}
    {screen === 'trainingComplete' && <TransitionScreen heading="Training Complete" text="Your measurements joined the shared classifier, along with samples contributed by earlier participants on this browser. Now let’s see how it reads a new expression." button="Enter the Meme Booth" onClick={enterMemeBooth} photos={trainingPhotos} onDownload={() => downloadStrip(trainingPhotos, false)} />}
    {screen === 'memeIntro' && <InstructionScreen
      eyebrow="stage three / try the meme booth"
      heading="Try the meme booth"
      text="The trained model uses all samples saved by consenting participants on this browser, including categories you skipped. It may show “Uncertain” when no category is a confident match; its reading may differ from how you actually feel."
      steps={[
        'Make an expression and watch the matching meme change beside your live camera view.',
        'Adjust your expression to see how the model responds.',
        'When you’re happy with the result, select “Take photo.”'
      ]}
      button="Start Meme Booth"
      onClick={() => setScreen('meme')}
    />}
    {screen === 'meme' && <MemeBooth {...{
      memePhotos, captureMeme, captureBusy, flash, cameraState, cameraError,
      startCamera, videoRef, memeNotice, faceMeshReady, faceDetected,
      currentPredictedEmotion, currentDisplayedMeme, loadedMeme, predictionStatus,
      availableEmotions,
      handleLiveMemeLoad, handleLiveMemeError,
      onReviewInstructions: () => setScreen('memeIntro')
    }} />}
    {screen === 'evaluate' && <EvaluationScreen item={evaluations[evaluationIndex]} index={evaluationIndex} onEvaluate={recordEvaluation} />}
    {screen === 'results' && <ResultsScreen {...{ trainingPhotos, memePhotos, evaluations, reset }} />}
    <footer><span>are you influencing ai or is ai influencing you?</span></footer>
  </main>;
}

function BoothCamera({ videoRef, cameraState, cameraError, startCamera, countdown, flash, children }) {
  return <div className="booth-stage">
    <div className="camera-frame">
      <video ref={videoRef} muted playsInline className="webcam" />
      {cameraState !== 'ready' && <div className="camera-placeholder">
        {cameraState === 'error'
          ? <><TriangleAlert size={28} /><strong>Camera unavailable</strong><p>{cameraError}</p><button className="button cream" onClick={startCamera}>Try camera again</button></>
          : <><Camera size={28} /><strong>{cameraState === 'loading' ? 'Waking up the booth…' : 'Camera preview'}</strong><button className="button cream" onClick={startCamera}>Allow camera</button></>}
      </div>}
      {countdown && <div className="countdown" role="status" aria-live="polite"><span>{countdown}</span><small>hold that pose</small></div>}
      {flash && <div className="flash" />}{children}
    </div>
  </div>;
}

function JourneyProgress({ currentStage, trainingDataCount }) {
  return <nav className="journey-progress" aria-label="Photobooth progress">
    <ol>
      {JOURNEY_STAGES.map((stage, index) => (
        <li
          key={stage}
          className={index < currentStage ? 'complete' : index === currentStage ? 'current' : ''}
          aria-current={index === currentStage ? 'step' : undefined}
        >
          <span className="journey-step-number">{String(index + 1).padStart(2, '0')}</span>
          <span>{stage}</span>
        </li>
      ))}
    </ol>
    <div className="model-data-count" role="status">
      <strong>{trainingDataCount}</strong>
      <span>{trainingDataCount === 1 ? 'data point' : 'data points'} in use</span>
    </div>
  </nav>;
}

function IntroScreen({ onStart }) {
  return <section className="instruction-card intro-card">
    <div className="intro-copy">
      <div className="eyebrow"><span className="eyebrow-dot" /> a tiny expression experiment</div>
      <h1>Welcome to <em>Purrception!</em></h1>
      <p className="intro-tagline">Can AI read your expressions?</p>
      <p>Train a tiny model with your expressions, then see which cat meme it picks for you.</p>
      <button className="button yellow" onClick={onStart}>Start Training <ChevronRight size={17} /></button>
    </div>
    <CatDoodle className="intro-cat" />
  </section>;
}

function HowItWorksScreen({ onContinue }) {
  const steps = [
    {
      icon: Camera,
      title: 'Train the model',
      text: 'Choose up to four expressions and hold each pose while the camera learns from facial measurements.',
      detail: '1-4 guided training shots'
    },
    {
      icon: Sparkles,
      title: 'Try the meme booth',
      text: 'Make an expression, then capture its matching cat meme after the 3-second countdown.',
      detail: '4 photo + meme shots'
    },
    {
      icon: Download,
      title: 'Keep your photo strip',
      text: 'Review the model’s interpretations, then download your finished strip.',
      detail: 'Your camera analysis stays in this browser'
    }
  ];
  return <section className="instruction-card how-it-works-page">
    <header className="how-it-works-heading">
      <div>
        <div className="eyebrow"><span className="eyebrow-dot purple" /> how it works · 3 simple steps</div>
        <h1>Ready for a <em>photo booth?</em></h1>
        <p>Here’s what you’ll do, from training to your finished strip.</p>
      </div>
    </header>
    <div className="how-it-works-steps">
      {steps.map(({ icon: Icon, title, text, detail }, index) => <article className="how-it-works-step" key={title}>
        <div className="how-it-works-step-top">
          <span className={`how-it-works-icon step-${index + 1}`}><Icon size={28} strokeWidth={1.8} /></span>
          <span className="how-it-works-number">0{index + 1}</span>
        </div>
        <h2>{title}</h2>
        <p>{text}</p>
        <strong>{detail}</strong>
      </article>)}
    </div>
    <div className="how-it-works-footer">
      <button className="button yellow" onClick={onContinue}>Continue to consent <ChevronRight size={17} /></button>
      <span>Next: review and accept the consent details before camera access.</span>
    </div>
  </section>;
}

function ConsentScreen({ onAgree, onExit }) {
  const [checked, setChecked] = useState(false);

  return <section className="instruction-card consent-card">
    <div className="eyebrow"><span className="eyebrow-dot" /> required consent / before camera access</div>
    <h1>Before you begin: <em>image capture and model training</em></h1>
    <p className="consent-lead">The camera analyzes live expressions for training. Labeled facial measurements train the model; separate still photos make your strip.</p>
    <div className="consent-summary">
      <div><h2>What is collected</h2><p>Labeled facial measurements and up to four training and four meme-booth photos.</p></div>
      <div><h2>Where it stays</h2><p>Measurements stay in this browser’s local storage until cleared in browser site-data settings. They are not uploaded to an app server.</p></div>
      <div><h2>How to clear it</h2><p>Photos clear for each new participant. Measurements remain available to future participants until you clear this site’s data.</p></div>
    </div>
    <details className="consent-full-terms">
      <summary>Read full Terms &amp; Conditions</summary>
      <div className="consent-details">
        <h2>Image capture and model training</h2>
        <p>During the first training step, the camera analyzes live images of you as you follow expression prompts. FaceMesh processes live camera frames into normalized facial-landmark measurements. Those labeled measurements train the classifier. A separate final still image is captured for your photo strip; still-image pixels are not model input.</p>
        <h2>Data, access and deletion</h2>
        <ul>
          <li><strong>Processing and storage:</strong> Camera frames are processed in this browser. Labeled facial-landmark measurements (not face images) are saved cumulatively in this browser’s local storage and used to train the classifier for later participants on this browser until you clear this site’s data. The app does not upload measurements to an application server. Training and meme-booth still photos are held separately in page memory for the current participant’s strips, are not classifier input, and clear when starting another participant or closing the page.</li>
          <li><strong>Who can access it:</strong> Measurements are available to this site in the same browser profile and may be accessible to someone with access to that profile or its site data. They are not shared across browsers or devices. This project has no participant accounts or app backend. A downloaded photo strip is a file on your device.</li>
          <li><strong>When it is cleared:</strong> Measurements remain in this browser’s local storage across participants and page refreshes until you clear them in browser site-data settings. “Start another participant” clears only current photos and results. The app does not delete downloaded photo strips.</li>
        </ul>
        <p className="consent-unknown"><strong>Third-party services:</strong> The project loads ml5/MediaPipe dependencies. The repository does not establish what network or hosting logs those providers retain, or who can access them. No participant images or landmark measurements are sent by the app to an application server. Confirm provider and hosting practices before public use.</p>
        <p>Predictions interpret visible expressions and may not reflect how you actually feel. Expression labels describe the face performed for the camera, not your actual feelings.</p>
      </div>
    </details>
    <ol className="instruction-steps consent-steps">
      <li>Camera starts only after consent and when training begins.</li>
      <li>Decline to exit without starting the camera.</li>
    </ol>
    <label className="consent-checkbox">
      <input type="checkbox" checked={checked} onChange={event => setChecked(event.target.checked)} />
      <span>I consent to live camera analysis and capture of my training photos, and to saving my labeled facial measurements cumulatively in this browser so they can train future participants’ sessions until this site’s data is cleared.</span>
    </label>
    <div className="consent-actions">
      <button className="button yellow" onClick={onAgree} disabled={!checked}>I agree — continue to training</button>
      <button className="button cream dark-text" onClick={onExit}>Exit without participating</button>
    </div>
  </section>;
}

function DeclinedScreen({ onReturn }) {
  return <section className="instruction-card">
    <div className="eyebrow"><span className="eyebrow-dot" /> participation ended</div>
    <h1>You’re all set to <em>leave.</em></h1>
    <p>You declined consent. The camera was not started, and this visit did not collect training images or facial measurements.</p>
    <button className="button cream dark-text" onClick={onReturn}>Return to welcome</button>
  </section>;
}

function TrainingSelection({ selectedEmotions, toggleEmotion, onContinue, canUseModel, onEnterMemeBooth }) {
  return <section className="booth-page selection-page">
    <header className="selection-heading">
      <div className="eyebrow"><span className="eyebrow-dot" /> step 2 · training</div>
      <h1>Pick up to four <em>expressions.</em></h1>
      <p>Choose the faces you’ll make for the camera. Your labeled measurements join the shared dataset saved by earlier participants on this browser.</p>
    </header>
    <div className="selection-layout">
      <aside className="selection-notes">
        <h2>Before the camera</h2>
        <ol className="instruction-steps selection-steps">
          <li>Choose one to four different expressions.</li>
          <li>Follow each prompt and hold your face while it captures.</li>
          <li>The model learns from measurements; photos are saved separately for your strip.</li>
        </ol>
        <p>There’s no single “right” face. Show the expressions in your own way.</p>
      </aside>
      <div className="selection-workspace">
        <EmotionPicker {...{ selectedEmotions, toggleEmotion }} />
        <div className="selection-footer">
          <b>{selectedEmotions.length} of 4 chosen</b>
          {selectedEmotions.length > 0 && <button className="button yellow" onClick={onContinue}>Continue to training <ChevronRight size={17} /></button>}
          {canUseModel && <button className="button dark" onClick={onEnterMemeBooth}>Use Meme Booth without training <ChevronRight size={17} /></button>}
        </div>
      </div>
    </div>
  </section>;
}

function InstructionScreen({ eyebrow, heading, text, detail, steps = [], button, onClick }) {
  return <section className="instruction-card"><div className="eyebrow"><span className="eyebrow-dot purple" /> {eyebrow}</div><h1>{heading}</h1><p>{text}</p>{detail && <strong className="instruction-detail">{detail}</strong>}{steps.length > 0 && <ol className="instruction-steps">{steps.map(step => <li key={step}>{step}</li>)}</ol>}<button className="button yellow" onClick={onClick}>{button} <ChevronRight size={17} /></button></section>;
}

function TransitionScreen({ heading, text, button, onClick, photos, onDownload }) {
  return <section className="instruction-card transition-screen">
    <div className="transition-copy">
      <div className="eyebrow"><span className="eyebrow-dot" /> your training photos are ready</div>
      <h1>{heading}</h1>
      <p>{text}</p>
      <div className="transition-actions">
        <button className="button cream dark-text" onClick={onDownload}><Download size={17} /> Download Training Strip</button>
        <button className="button dark" onClick={onClick}>{button} <ChevronRight size={17} /></button>
      </div>
    </div>
    <div className="transition-photos">
      <PhotoStrip photos={photos} type="training" />
    </div>
  </section>;
}

function EvaluationScreen({ item, index, onEvaluate }) {
  if (!item) return <section className="evaluation-card">
    <div className="eyebrow"><span className="eyebrow-dot purple" /> evaluate the interpretation</div>
    <h1>Review the AI’s interpretation.</h1>
    <p>Capture a photo in the meme booth first to review a prediction here.</p>
  </section>;
  return <section className="evaluation-card"><div className="eyebrow"><span className="eyebrow-dot purple" /> evaluate the interpretation</div><h1>AI read your expression as: <em>{item?.label}</em></h1><p className="evaluation-progress">{index + 1} of 4 evaluated</p><div className="evaluation-pair"><img src={item?.photo} alt={`Participant photo ${index + 1}`} /><img src={item?.meme} alt={`${item?.label} cat meme`} /></div><h2>Did the AI read your expression the way you intended?</h2><div className="evaluation-actions"><button className="button yes" onClick={() => onEvaluate(true)}>Yes</button><button className="button no" onClick={() => onEvaluate(false)}>No</button></div></section>;
}

function ResultsScreen({ trainingPhotos, memePhotos, evaluations, reset }) {
  const agreementCount = evaluations.filter(item => item.accurate).length;
  return <section className="results-screen">
    <div className="results-summary">
      <div className="booth-intro">
        <div className="eyebrow"><span className="eyebrow-dot" /> stage four / download</div>
        <h1>The AI got <em>{agreementCount} out of 4</em> right.</h1>
        <p className="results-agreement">You agreed with the AI <strong>{agreementCount * 25}%</strong> of the time.</p>
      </div>
      <p className="closing-message"><b>Thanks for training the AI.</b><br />Your expressions helped teach the system, and your feedback helped evaluate its interpretations.</p>
      <div className="strip-actions"><button className="button cream dark-text" onClick={reset}><RefreshCw size={16} /> Start another participant</button></div>
    </div>
    <div className="results-strips">
      <section className="results-strip-card" aria-label="Training photo strip">
        <PhotoStrip photos={trainingPhotos} type="training" />
        <button className="button dark" onClick={() => downloadStrip(trainingPhotos, false)}><Download size={17} /> Download training strip</button>
      </section>
      <section className="results-strip-card" aria-label="Meme photo strip">
        <PhotoStrip photos={memePhotos} type="meme" />
        <button className="button dark" onClick={() => downloadStrip(memePhotos)}><Download size={17} /> Download meme strip</button>
      </section>
    </div>
  </section>;
}

function TrainingBooth(props) {
  const {
    selectedEmotions, toggleEmotion, currentEmotion, trainingIndex, trainingPhotos,
    runCountdown, captureBusy, countdown, flash, cameraState, cameraError,
    startCamera, videoRef, enterMemeBooth, notice, modelReady, faceMeshReady,
    trainingCaptureStatus, reset
  } = props;
  const choosing = selectedEmotions.length === 0;
  const complete = trainingPhotos.length >= selectedEmotions.length;
  const statusLabel = trainingCaptureStatus === 'capturing'
    ? 'Capturing training examples'
    : trainingCaptureStatus === 'complete' ? 'Capture complete' : '';
  const retrying = Boolean(notice && !complete);
  return <section className="booth-page training-page">
    <div className="booth-intro"><div className="eyebrow"><span className="eyebrow-dot" /> stage two / train the model</div><h1>Teach it <em>your face.</em></h1><p>Follow each expression prompt while the model learns from labeled facial measurements.</p></div>
    {choosing ? <EmotionPicker {...{ selectedEmotions, toggleEmotion }} /> : <div className="booth-layout training-layout">
      <div className="training-camera-column">
        <BoothCamera {...props}>
          <div className="booth-prompt">
            <span style={{ '--emotion-color': EMOTION_META[currentEmotion]?.color }}>training photo {trainingIndex + 1} of {selectedEmotions.length}</span>
            <strong>{complete ? 'Training complete!' : EMOTION_META[currentEmotion].prompt}</strong>
            <small>{complete ? 'Your selected training photos are ready.' : 'Follow the prompt and hold your pose.'}</small>
          </div>
        </BoothCamera>
        <div className="training-photo-progress">
          <div className="training-photo-progress-status" role="group" aria-label={`${trainingPhotos.length} of ${selectedEmotions.length} training photos captured`}>
            <div className="progress-dots" aria-hidden="true">{selectedEmotions.map((label, index) =>
              <i key={label} className={index < trainingPhotos.length ? 'on' : ''} style={{ '--dot': EMOTION_META[label].color }} />
            )}</div>
            <span className="meme-progress">{trainingPhotos.length} / {selectedEmotions.length} photos captured</span>
          </div>
          {complete && <><h2 className="thank-you">Your expressions are trained.</h2><div className="strip-actions"><button className="button dark" onClick={enterMemeBooth}>Start posing freely <ChevronRight size={17} /></button><button className="button cream dark-text" onClick={reset}><RefreshCw size={16} /> Start another participant</button></div></>}
        </div>
        <div className="training-guidance" aria-live="polite">
          {statusLabel && <strong className={`training-status ${trainingCaptureStatus}`}>{statusLabel}</strong>}
          <p>{complete ? 'Training complete.' : `Hold ${EMOTION_META[currentEmotion].prompt.toLowerCase()} during the countdown.`} Live measurements train the model; a separate still is saved for your strip.</p>
        </div>
        <div className="booth-controls">
          {!complete
            ? <button className="button yellow wide" onClick={() => runCountdown(() => props.captureTraining?.())} disabled={captureBusy || countdown || !faceMeshReady}>
              <Camera size={18} /> {captureBusy ? 'Saving example…' : retrying ? 'Retry capture' : faceMeshReady ? `Capture ${currentEmotion}` : 'Starting face tracking…'}
            </button>
            : <button className="button yellow wide" onClick={enterMemeBooth}><ChevronRight size={17} /> Enter Meme Booth</button>}
        </div>
      </div>
    </div>}
    {choosing && <div className="selection-footer"><b>{selectedEmotions.length} of 4 emotions selected</b><span>Choose at least one label to start training.</span></div>}
    {notice && <p className="notice" role="status" aria-live="polite">{notice}</p>}
    {modelReady && <div className="model-panel"><div><b>Local model updated</b><p>Your measurements joined the examples saved in this browser. The Meme Booth compares expressions with the accumulated examples.</p></div><button className="button dark" onClick={enterMemeBooth}>Continue <ChevronRight size={16} /></button></div>}
  </section>;
}

function EmotionPicker({ selectedEmotions, toggleEmotion }) {
  return <div className="emotion-picker">  <div className="picker-heading"><div><b>Choose up to four training emotions</b><p>Select one to four buttons. Your choices will stay highlighted.</p></div><span>{selectedEmotions.length}/4</span></div><div className="emotion-grid">{EMOTIONS.map(emotion => {
    const selected = selectedEmotions.includes(emotion);
    return <button key={emotion} className={`emotion-option ${selected ? 'selected' : ''}`} onClick={() => toggleEmotion(emotion)} disabled={!selected && selectedEmotions.length >= TRAINING_COUNT} aria-pressed={selected} style={{ '--emotion-color': EMOTION_META[emotion].color }}><span className="emotion-emoji">{EMOTION_META[emotion].emoji}</span><span>{emotion}</span>{selected && <Check size={16} />}</button>;
  })}</div></div>;
}

function MemeBooth(props) {
  const {
    memePhotos, captureMeme, captureBusy, countdown, flash, cameraState, cameraError, startCamera,
    videoRef, memeNotice, faceMeshReady, faceDetected, currentPredictedEmotion,
    currentDisplayedMeme, loadedMeme, handleLiveMemeLoad, handleLiveMemeError,
    onReviewInstructions, predictionStatus, availableEmotions
  } = props;
  const canCapture = faceMeshReady
    && cameraState === 'ready'
    && faceDetected
    && Boolean(currentPredictedEmotion)
    && Boolean(currentDisplayedMeme)
    && loadedMeme === currentDisplayedMeme;
  const readingMessage = !faceDetected
    ? 'Move into frame so the AI can read your expression.'
    : predictionStatus === 'uncertain'
      ? 'Uncertain — try a clearer expression.'
      : 'Reading your expression…';
  const retryingCapture = memeNotice.toLowerCase().includes('photo could not be captured');

  return <section className="booth-page">
    <div className="booth-intro"><div className="eyebrow"><span className="eyebrow-dot purple" /> stage three / try the meme booth</div><h1>Pose <em>your way.</em></h1><p>Change your expression and watch the matching cat meme update. Take a photo when you like the pairing.</p></div>
    <div className="meme-live-layout">
      <div className="meme-live-camera">
        <BoothCamera {...{ videoRef, cameraState, cameraError, startCamera, countdown, flash }} />
        <p className="meme-panel-label">Live camera</p>
      </div>
      <section className="meme-live-result" aria-live="polite">
        <div className="meme-live-panel">
          {currentDisplayedMeme && <img
            key={currentDisplayedMeme}
            src={currentDisplayedMeme}
            alt={`${currentPredictedEmotion} cat meme`}
            onLoad={() => handleLiveMemeLoad(currentDisplayedMeme)}
            onError={handleLiveMemeError}
          />}
          {!currentDisplayedMeme && <p className="meme-live-placeholder">{readingMessage}</p>}
        </div>
        <p className={`meme-panel-label ${predictionStatus === 'uncertain' ? 'uncertain' : ''}`}>
          {currentPredictedEmotion
            ? `AI reads your expression as: ${currentPredictedEmotion.toUpperCase()}`
            : readingMessage}
        </p>
      </section>
    </div>
    <div className="meme-capture-action">
      <span className="shot-counter">Shot {memePhotos.length + 1} of {MEME_COUNT}</span>
      <button
        className="button yellow wide meme-capture-button"
        onClick={captureMeme}
        disabled={captureBusy || !canCapture}
        aria-label={captureBusy ? 'Capturing image' : 'Capture Image'}
      >
        <Camera size={18} />
        {captureBusy ? 'Capturing image…' : retryingCapture ? 'Retry capture' : 'Capture Image'}
      </button>
    </div>
    <div className="meme-guidance">
      <p>Make an expression. When the matching meme appears, capture your photo.</p>
      <p>The model reads expressions, not feelings.</p>
      {availableEmotions.length > 0 && <p className="available-emotions"><strong>Model categories available:</strong> {availableEmotions.join(', ')}</p>}
    </div>
    <div className="meme-booth-controls">
      <div className="progress-dots">{[0, 1, 2, 3].map(index =>
        <i key={index} className={index < memePhotos.length ? 'on' : ''} style={{ '--dot': '#8e72c5' }} />
      )}</div>
      <span className="meme-progress">{memePhotos.length} / {MEME_COUNT} photos captured</span>
      <div className="meme-action-buttons">
        <button className="button cream dark-text" onClick={onReviewInstructions} disabled={captureBusy}>Review steps</button>
      </div>
    </div>
    {memeNotice && <p className="notice" role="status" aria-live="polite">{memeNotice}</p>}
  </section>;
}

function EmptyStrip({ type, photos = [] }) {
  return <div className={`empty-strip ${type}`}>
    <div className="strip-top"><CatDoodle className="strip-cat" /> {type === 'meme' ? 'meme strip preview' : 'training photo strip'}</div>
    {[0, 1, 2, 3].map(index => {
      const item = photos[index];
      return item
        ? <div className="strip-row" key={`${item.label}-${index}`}>
          <div className="strip-photo" style={{ '--emotion-color': EMOTION_META[item.label]?.color }}>
            <img src={item.photo} alt={`Participant ${index + 1}`} />
            <small>{index + 1} · {item.label}</small>
          </div>
          {type === 'meme' && <div className="strip-meme">
            <img src={item.meme} alt={`${item.label} cat meme`} />
            <small>{item.label} match</small>
          </div>}
        </div>
        : <div className={`empty-row ${type}`} key={`empty-${index}`}><span>{index + 1}</span><i>{type === 'meme' ? 'pose + cat' : 'waiting for a face'}</i></div>;
    })}
  </div>;
}

function PhotoStrip({ photos, type }) {
  if (!photos.length) return <EmptyStrip type={type} />;
  return <div className={`photo-strip ${type}`}>
    <div className="strip-top"><CatDoodle className="strip-cat" /> {type === 'meme' ? 'purrception' : 'training photo strip'}</div>
    {photos.map((item, index) => <div className="strip-row" key={`${item.label}-${index}`}>
      <div className="strip-photo" style={{ '--emotion-color': EMOTION_META[item.label]?.color }}>
        <img src={item.photo} alt={`Participant ${index + 1}`} />
        <small>{index + 1} · {item.label}</small>
      </div>
      {type === 'meme' && <div className="strip-meme">
        <img src={item.meme} alt={`${item.label} cat meme`} />
        <small>{item.label} match</small>
      </div>}
    </div>)}
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
