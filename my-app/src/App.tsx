import React, { useRef, useState, useEffect } from "react";
import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";

const SERVER_URL = "http://localhost:8000";

function Proctoring() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [embedding, setEmbedding] = useState<number[] | null>(null);
  const [phoneDetected, setPhoneDetected] = useState(false);
  const [identityVerified, setIdentityVerified] = useState(false);
  const [multipleFaces, setMultipleFaces] = useState(false);
  const [noFace, setNoFace] = useState(false);
  const [similarity, setSimilarity] = useState<number | null>(null);

  const [faceDetector, setFaceDetector] = useState<FaceDetector | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [enrollmentStatus, setEnrollmentStatus] = useState("");

  const [boundingBox, setBoundingBox] = useState<any | null>(null);
  const [phoneDetectionCount, setPhoneDetectionCount] = useState(0);
  const PHONE_DETECTION_THRESHOLD = 5;

  const [mismatchViolationCount, setMismatchViolationCount] = useState(0);
  const IDENTITY_MISMATCH_THRESHOLD = 20; // 20 sec continuous mismatch
  const MAX_MISMATCH_VIOLATIONS = 3;      // 3 strikes rule


  // Start webcam
  useEffect(() => {
    navigator.mediaDevices
      .getUserMedia({ video: true })
      .then((stream) => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
        }
      })
      .catch((err) => console.error("Error accessing webcam:", err));
  }, []);

  // Initialize the MediaPipe Face Detector
  useEffect(() => {
    const createFaceDetector = async () => {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
      );
      const detector = await FaceDetector.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
      });
      setFaceDetector(detector);
      setIsLoading(false);
    };
    createFaceDetector();
  }, []);

  // Capture current frame as Blob
  const captureFrame = (): Promise<Blob> => {
    return new Promise((resolve, reject) => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas) return reject("Video or canvas not ready");

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      if (!ctx) return reject("Canvas context not available");

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      canvas.toBlob(
        (blob) => {
          if (blob) resolve(blob);
          else reject("Failed to capture frame");
        },
        "image/jpeg",
        0.9
      );
    });
  };

  // Enrollment: Capture face and get embedding
  const handleEnroll = async () => {
    if (!faceDetector || !videoRef.current) {
      alert("Face detector not ready.");
      return;
    }

    setIsLoading(true);
    setEnrollmentStatus("Starting enrollment...");
    const formData = new FormData();
    const requiredFrames = 300;
    let capturedFrames = 0;

    while (capturedFrames < requiredFrames) {
      if (!videoRef.current || videoRef.current.paused || videoRef.current.ended) {
        await new Promise((res) => setTimeout(res, 100));
        continue;
      }

      const detections = faceDetector.detectForVideo(videoRef.current, performance.now());

      if (detections && detections.detections.length === 1) {
        const frameBlob = await captureFrame();
        formData.append("files", frameBlob, `frame_${capturedFrames}.jpg`);
        capturedFrames++;
        setEnrollmentStatus(`Captured ${capturedFrames}/${requiredFrames} valid frames...`);
      }
      await new Promise((res) => setTimeout(res, 100));
    }

    setEnrollmentStatus("Processing images...");
    const res = await fetch(`${SERVER_URL}/enroll-face`, {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (data.success) {
      setEmbedding(data.embedding);
      alert(`Enrollment successful!`);
    } else {
      alert("Enrollment failed: " + data.error);
    }
    setIsLoading(false);
    setEnrollmentStatus("");
  };

  // Continuous proctoring once embedding is ready
  useEffect(() => {
    if (!embedding || !faceDetector) return;

    let noFaceStartTime: number | null = null; // track when face disappeared
    let alertTriggeredTimes: number[] = [];    // store triggered alerts
    let identityMismatchStartTime: number | null = null; // ✅ NEW: Track when mismatch starts

    const interval = setInterval(async () => {
      if (!videoRef.current || videoRef.current.paused || videoRef.current.ended || !faceDetector) {
        return;
      }

      const detectionsResult = faceDetector.detectForVideo(videoRef.current, performance.now());
      const detections = detectionsResult ? detectionsResult.detections : [];

      if (detections.length === 0) {
        setNoFace(true);
        setMultipleFaces(false);
        setIdentityVerified(false);
        setSimilarity(null);
        setPhoneDetected(false);
        setBoundingBox(null);

        //  Start tracking no-face duration
        if (noFaceStartTime === null) {
          noFaceStartTime = Date.now();
          alertTriggeredTimes = []; // reset when new no-face event starts
        }

        const elapsed = (Date.now() - noFaceStartTime) / 1000; // in seconds

        //  Alert after 30 sec if not already triggered
        if (elapsed >= 30 && !alertTriggeredTimes.includes(30)) {
          alert("⚠️ Face not detected for 30 seconds! Please return to the screen.");
          alertTriggeredTimes.push(30);
        }

        //  Alert every 30 sec after first one (60, 90, 120)
        const nextAlertTime = Math.floor(elapsed / 30) * 30;
        if (
          elapsed >= 60 &&
          nextAlertTime % 30 === 0 &&
          !alertTriggeredTimes.includes(nextAlertTime) &&
          elapsed < 150
        ) {
          alert(` Face still not detected for ${nextAlertTime} seconds! Please return.`);
          alertTriggeredTimes.push(nextAlertTime);
        }

        //  Final alert at 150 sec (2.5 min)
        if (elapsed >= 150 && !alertTriggeredTimes.includes(150)) {
          alert("🚨 Face not detected for 2.5 minutes. Test is now submitted.");
          alertTriggeredTimes.push(150);

        }

        return;
      }

      //  Reset tracking when face returns
      noFaceStartTime = null;
      alertTriggeredTimes = [];

      if (detections.length > 1) {
        setMultipleFaces(true);
        setNoFace(false);
        setIdentityVerified(false);
        setSimilarity(null);
        setPhoneDetected(false);
        setBoundingBox(null);
        return;
      }

      setNoFace(false);
      setMultipleFaces(false);
      setBoundingBox(detections[0].boundingBox || null);

      try {
        const frameBlob = await captureFrame();
        const formData = new FormData();
        formData.append("file", frameBlob, "frame.jpg");
        formData.append("reference_embedding", (embedding as number[]).join(","));

        const res = await fetch(`${SERVER_URL}/analyze-frame`, {
          method: "POST",
          body: formData,
        });
        const data = await res.json();

        setPhoneDetected(data.phone_detected);
        setIdentityVerified(data.identity_verified);
        setSimilarity(data.similarity);

        //  Count how many times phone is detected during test
        if (data.phone_detected) {
          setPhoneDetectionCount(prev => {
            const newCount = prev + 1;

            // Alert if threshold exceeded
            if(newCount > PHONE_DETECTION_THRESHOLD){
              alert("🚨 Too many phone detections. Test will be auto-submitted.");
            }
            else if (newCount === PHONE_DETECTION_THRESHOLD) {
              alert(`🚨 Mobile phone detected ${newCount} times! This violates the test policy.`);
            }else{
              alert(`🚨 Mobile phone detected ${newCount} times!`);
            }
            

            return newCount;
          });
        }

        // Track continuous identity mismatch duration
        if (!data.identity_verified) {
          if (identityMismatchStartTime === null) {
            identityMismatchStartTime = Date.now();
          }

          const mismatchDuration = (Date.now() - identityMismatchStartTime) / 1000; // in seconds

          if (mismatchDuration >= IDENTITY_MISMATCH_THRESHOLD) {
            setMismatchViolationCount(prev => {
              const newCount = prev + 1;

              // Alert after each 20-sec mismatch event
              alert(`⚠️ Identity mismatch detected for ${IDENTITY_MISMATCH_THRESHOLD} seconds.`);

              // Check if 3 violations occurred
              if (newCount >= MAX_MISMATCH_VIOLATIONS) {
                alert("🚨 Identity mismatch detected 3 times. Test will be auto-submitted.");
                
              }

              return newCount;
            });

            // Reset timer so that next 20-sec window is tracked separately
            identityMismatchStartTime = null;
          }
        } else {
          // Reset mismatch tracking if identity is verified again
          identityMismatchStartTime = null;
        }



      } catch (err) {
        console.error("Proctoring error:", err);
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [embedding, faceDetector]);

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", minHeight: "100vh" }}>
      <h2>📹 Proctoring System</h2>

      <div style={{ position: 'relative', width: '640px', height: '480px' }}>
        <video ref={videoRef} autoPlay playsInline muted style={{ border: '2px solid black', borderRadius: '8px', width: '100%', height: '100%' }} />

        {boundingBox && videoRef.current && videoRef.current.videoWidth > 0 && (
          <div
            style={{
              position: 'absolute',
              border: '4px solid #00FF00',
              borderRadius: '8px',
              left: `${(boundingBox.originX / videoRef.current.videoWidth) * 100}%`,
              top: `${(boundingBox.originY / videoRef.current.videoHeight) * 100}%`,
              width: `${(boundingBox.width / videoRef.current.videoWidth) * 100}%`,
              height: `${(boundingBox.height / videoRef.current.videoHeight) * 100}%`,
              boxSizing: 'border-box',
            }}
          />
        )}
      </div>

      <canvas ref={canvasRef} style={{ display: "none" }} />

      {!embedding && (
        <div style={{ marginTop: '20px', textAlign: 'center' }}>
          <button
            onClick={handleEnroll}
            disabled={isLoading}
            style={{
              padding: "12px 20px", background: isLoading ? "#ccc" : "#4CAF50",
              color: "#fff", border: "none", borderRadius: "8px", cursor: isLoading ? "not-allowed" : "pointer",
            }}
          >
            {isLoading ? "Loading Model..." : "Enroll Face"}
          </button>
          {enrollmentStatus && <p>{enrollmentStatus}</p>}
        </div>
      )}

      {embedding && (
        <div style={{ marginTop: "30px", fontSize: "18px", border: '1px solid #ddd', padding: '20px', borderRadius: '8px', width: '600px' }}>
          <p><strong>📱 Phone Detected:</strong> {phoneDetected ? "🚨 YES" : "✅ NO"}</p>
          <p><strong>🧑 Identity Verified:</strong> {identityVerified ? "✅ YES" : "❌ NO"}</p>
          <p><strong>🔁 Multiple Faces:</strong> {multipleFaces ? "🚨 YES" : "✅ NO"}</p>
          <p><strong>🙈 No Face:</strong> {noFace ? "🚨 YES" : "✅ NO"}</p>
          <p><strong>📊 Similarity:</strong> {similarity ? similarity.toFixed(2) : "N/A"}</p>
        </div>
      )}
    </div>
  );
}

export default Proctoring;