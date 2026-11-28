"""
app.py  -  web demo: baseline vs risk-aware alerts on the same video.

Run (from C:\\datasets, with assist_core.py and assist_run.py in the same folder):
    python -m pip install streamlit ultralytics opencv-python numpy pandas
    streamlit run app.py
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import winsound
import queue
import threading
import wave

import pandas as pd
import streamlit as st

from assist_core import Config
from assist_run import (YoloDetector, kitti_sequences, kitti_source, run, summarize,
                        video_source)

st.set_page_config(page_title="Risk-aware assistive navigation demo", layout="wide")
st.title("Risk-aware alerts for assistive navigation")
st.caption("Same detections, two alert strategies. Left: announce every detection (baseline). "
           "Right: tracked, smoothed distance with risk-based alert prioritisation (proposed). "
           "Research demo, not a safety device.")


def embed_html(html, height):
    """Browser-side button. components.html still works but is being retired, so fall back to st.iframe."""
    try:
        import streamlit.components.v1 as components
        components.html(html, height=height)
    except Exception:
        st.iframe(html, height=height)


_TTS_CODE = (
    "import sys, pyttsx3\n"
    "text, out = sys.argv[1], sys.argv[2]\n"
    "e = pyttsx3.init()\n"
    "e.setProperty('rate', 170)\n"
    "e.save_to_file(text, out)\n"
    "e.runAndWait()\n"
)


@st.cache_data(show_spinner=False)
def synth_wav(text):
    """Offline text-to-speech on the computer running the app (Windows voices through pyttsx3).
    Runs in a separate process because Windows speech needs the main thread of its own process."""
    out = os.path.join(tempfile.gettempdir(), "alert_" + hashlib.md5(text.encode()).hexdigest() + ".wav")
    r = subprocess.run([sys.executable, "-c", _TTS_CODE, text, out],
                       capture_output=True, text=True, timeout=90)
    if r.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) < 1000:
        raise RuntimeError((r.stderr or "no audio was produced").strip()[-400:])
    with open(out, "rb") as f:
        return f.read()

def play_alerts_automatically(records, start_idx, dt):
    playback_log = []
    skipped_alerts = []
    prepared_by_frame = {}
    priority_map = {"critical": 0, "medium": 1, "low": 2}
    total = sum(bool(r.get("proposed_alerts") or r.get("proposed_msg")) for r in records[start_idx:])
    prepared_count = 0
    status = st.empty()
    for record in records[start_idx:]:
        alerts = record.get("proposed_alerts", [])
        if not alerts and record.get("proposed_msg"):
            alerts = [{"level": record.get("proposed_level", "medium"), "message": record["proposed_msg"]}]
        if not alerts:
            continue
        ordered_alerts = sorted(alerts, key=lambda a: priority_map.get(a.get("level", "medium"), 1))
        messages = []
        levels = []
        for alert in ordered_alerts:
            message = alert.get("message", "")
            level = alert.get("level", "medium")
            if message:
                messages.append(("Critical. " if level == "critical" else "") + message)
                levels.append(level)
        if not messages:
            continue
        combined_message = ". ".join(messages)
        try:
            preparation_start = time.perf_counter()
            wav = synth_wav(combined_message)
            temp_path = os.path.join(tempfile.gettempdir(), "priority_alert_" + hashlib.md5(combined_message.encode()).hexdigest() + ".wav")
            with open(temp_path, "wb") as f:
                f.write(wav)
            with wave.open(temp_path, "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            preparation_ms = round((time.perf_counter() - preparation_start) * 1000, 2)
            prepared_by_frame[record["frame"]] = (temp_path, duration, preparation_ms, combined_message, len(messages), levels)
        except Exception as e:
            skipped_alerts.append({"frame": record["frame"], "video_time": record["t"], "message": combined_message, "reason": str(e)})
        prepared_count += 1
        status.text(f"Preparing audio: {prepared_count}/{total}")
    status.empty()
    if start_idx >= len(records):
        return 0, playback_log, skipped_alerts
    video_start = records[start_idx]["t"]
    replay_start = time.perf_counter()
    paused_time = 0.0
    spoken_alert_count = 0
    for i in range(start_idx, len(records)):
        record = records[i]
        target_time = max(0, record["t"] - video_start) + paused_time
        elapsed = time.perf_counter() - replay_start
        if target_time > elapsed:
            time.sleep(target_time - elapsed)
        show(i)
        item = prepared_by_frame.get(record["frame"])
        if item is not None:
            path, duration, preparation_ms, message, alert_count, levels = item
            playback_start = time.perf_counter()
            winsound.PlaySound(path, winsound.SND_FILENAME)
            playback_end = time.perf_counter()
            playback_duration = playback_end - playback_start
            paused_time += playback_duration
            spoken_alert_count += alert_count
            playback_log.append({"frame": record["frame"], "video_time": record["t"], "message": message, "alert_count": alert_count, "levels": ", ".join(levels), "preparation_ms": preparation_ms, "queue_delay_ms": 0.0, "event_delay_ms": 0.0, "playback_duration_ms": round(playback_duration * 1000, 2)})
    return spoken_alert_count, playback_log, skipped_alerts

@st.cache_resource(show_spinner="Loading YOLO ...")
def get_detector(weights, conf, imgsz):
    return YoloDetector(weights, conf, imgsz)


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Input")
    source = st.radio("Source", ["KITTI sequence", "Upload video"])
    processing_mode = st.radio(
        "Processing mode",
        ["Offline processing + replay", "Real-time-paced video processing"],
        help="Offline mode processes the complete video first. Real-time-paced mode processes frames during playback and generates alerts as they occur."
    )
    if source == "KITTI sequence":
        root = st.text_input("KITTI folder", r"C:\datasets\kitti_tracking")
        seqs = kitti_sequences(root)
        seq = st.selectbox("Sequence", seqs) if seqs else None
        if not seqs:
            st.warning("No sequences found. Check the folder path.")
    else:
        upload = st.file_uploader("Video (mp4, avi, mov)", type=["mp4", "avi", "mov"])
        hfov = st.slider("Camera horizontal field of view (deg)", 40, 120, 70,
                         help="Used to estimate the focal length of an uploaded video. "
                              "Distances are only as good as this value.")
    process_entire_sequence = st.checkbox("Process entire sequence", value=False)

    if process_entire_sequence:
        max_frames = None
    else:
        max_frames = st.slider("Max frames to process", 30, 600, 200, step=10)
    st.header("Detector")
    weights = st.text_input("YOLO weights", "yolov8s.pt")
    conf = st.slider("Confidence threshold", 0.10, 0.80, 0.25, step=0.05)
    imgsz = st.selectbox("YOLO input size (px)", [640, 512, 416, 320], index=0,
                         help="Smaller is faster but may miss far objects. Re-fit the height calibration if you change it.")

    with st.expander("Alert settings (design parameters)"):
        path_w = st.slider("Walking corridor half-width (m)", 0.5, 1.5, 0.9, step=0.1)
        crit_dist = st.slider("Critical distance in path (m)", 1.5, 5.0, 3.0, step=0.5)
        top_k = st.slider("Top-K objects considered", 1, 5, 2)
        cooldown = st.slider("Reminder cooldown (s)", 1.0, 10.0, 4.0, step=0.5)

    go = st.button("Process", type="primary")


# ----------------------------------------------------------------- processing
if go:
    st.session_state.pop("result", None)
    try:
        records, imgs_p, imgs_b = [], [], []

        if source == "KITTI sequence":
            if not seq:
                st.stop()
            cfg, frames = kitti_source(root, seq)
        else:
            if upload is None:
                st.error("Upload a video first.")
                st.stop()
            tmp = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(upload.name)[1]
            )
            tmp.write(upload.read())
            tmp.close()
            cfg, frames = video_source(tmp.name, hfov_deg=hfov)

        cfg.path_half_width, cfg.critical_dist, cfg.top_k, cfg.cooldown = (
            path_w, crit_dist, top_k, cooldown
        )
        detector = get_detector(weights, conf, imgsz)
        status = st.empty()

        def update_progress(count):
            if count % 10 == 0:
                status.info(f"Processed {count} frames...")
        
        records, imgs_p, imgs_b = [], [], []
        if processing_mode == "Offline processing + replay":
            
            records, imgs_p, imgs_b = run(
                frames,
                detector,
                cfg,
                max_frames=max_frames,
                progress=update_progress
            )
            audio_log = []
            skipped_audio = []

        else:
            st.subheader("Real-time-paced processing")
            stream_c1, stream_c2 = st.columns(2)
            stream_c1.markdown("**Baseline**")
            stream_c2.markdown("**Proposed**")
            stream_ph1 = stream_c1.empty()
            stream_ph2 = stream_c2.empty()
            stream_msg1 = stream_c1.empty()
            stream_msg2 = stream_c2.empty()

            
            critical_prep_queue = queue.Queue(maxsize=20)
            normal_prep_queue = queue.Queue(maxsize=20)
            prepared_queue = queue.PriorityQueue()
            shutdown_requested = threading.Event()

            audio_log = []
            skipped_audio = []

            priority_map = {
                "critical": 0,
                "medium": 1,
                "low": 2
            }


            def preparation_worker(source_queue):
                while True:
                    item = source_queue.get()

                    try:
                        if item is None:
                            return

                        priority, sequence, payload = item
                        preparation_start = time.perf_counter()

                        wav_data = synth_wav(payload["message"])

                        temp_path = os.path.join(
                            tempfile.gettempdir(),
                            "stream_alert_" +
                            hashlib.md5(payload["message"].encode()).hexdigest() +
                            ".wav"
                        )

                        with open(temp_path, "wb") as f:
                            f.write(wav_data)

                        with wave.open(temp_path, "rb") as wav_file:
                            duration = (
                                wav_file.getnframes() / wav_file.getframerate()
                            )

                        payload["temp_path"] = temp_path
                        payload["duration"] = duration
                        payload["preparation_ms"] = (
                            time.perf_counter() - preparation_start
                        ) * 1000
                        payload["preparation_start"] = preparation_start

                        prepared_queue.put((priority, sequence, payload))

                    except Exception as e:
                        skipped_audio.append({
                            "message": str(item),
                            "reason": str(e)
                        })

                    finally:
                        source_queue.task_done()

            def audio_worker():
                current = None
                waiting = []
                stopping = False
                shutdown_mode = False
                critical_was_playing_at_shutdown = False
                final_selected = False
    
                def finish_current(interrupted=False):
                    nonlocal current
    
                    if current is None:
                        return
    
                    if interrupted:
                        winsound.PlaySound(None, winsound.SND_PURGE)
    
                    speech_end = time.perf_counter()
    
                    audio_log.append({
                        "frame": current["frame"],
                        "video_time": current["video_time"],
                        "tid": current["tid"],
                        "message": current["message"],
                        "level": current["level"],
                        "preparation_ms": round(current["preparation_ms"], 2),
                        "queue_wait_ms": round(current["queue_wait_ms"], 2),
                        "event_to_speech_start_ms": round(
                            (current["speech_start"] - current["event_time"]) * 1000, 2
                        ),
                        "playback_duration_ms": round(
                            (speech_end - current["speech_start"]) * 1000, 2
                        ),
                        "event_to_speech_end_ms": round(
                            (speech_end - current["event_time"]) * 1000, 2
                        ),
                        "status": "interrupted" if interrupted else "completed"
                    })
    
                    current = None
    
                def start_alert(item):
                    nonlocal current
    
                    priority, sequence, payload = item
                    speech_start = time.perf_counter()
    
                    winsound.PlaySound(
                        payload["temp_path"],
                        winsound.SND_FILENAME | winsound.SND_ASYNC
                    )
    
                    current = {
                        "frame": payload["frame"],
                        "video_time": payload["video_time"],
                        "tid": payload["tid"],
                        "message": payload["message"],
                        "level": payload["level"],
                        "event_time": payload["event_time"],
                        "speech_start": speech_start,
                        "end_time": speech_start + payload["duration"],
                        "preparation_ms": payload["preparation_ms"],
                        "queue_wait_ms": (
                            payload["preparation_start"] - payload["enqueue_time"]
                        ) * 1000
                    }
    
                while True:
    
                    if shutdown_requested.is_set() and not shutdown_mode:
                        shutdown_mode = True
                        critical_was_playing_at_shutdown = (
                            current is not None
                            and current["level"] == "critical"
                        )
    
                    try:
                        item = prepared_queue.get(timeout=0.03)
    
                        try:
                            priority, sequence, payload = item
    
                            if payload is None:
                                stopping = True
                            else:
                                waiting.append((priority, sequence, payload))
    
                        finally:
                            prepared_queue.task_done()
    
                    except queue.Empty:
                        pass
    
                    now = time.perf_counter()
    
                    if current is not None and now >= current["end_time"]:
                        finish_current()
    
                    if not shutdown_mode:
    
                        if current is not None and current["level"] != "critical":
                            if any(item[0] == 0 for item in waiting):
                                finish_current(interrupted=True)
    
                        if current is None and waiting:
                            waiting.sort(key=lambda item: (item[0], item[1]))
                            selected = waiting.pop(0)
    
                            priority, sequence, payload = selected
    
                            if (
                                priority != 0
                                and time.perf_counter() - payload["enqueue_time"] > 2.0
                            ):
                                skipped_audio.append({
                                    "frame": payload["frame"],
                                    "video_time": payload["video_time"],
                                    "tid": payload["tid"],
                                    "message": payload["message"],
                                    "reason": "Stale pending alert"
                                })
                            else:
                                start_alert(selected)
    
                    else:
    
                        if stopping and not final_selected:
    
                            if critical_was_playing_at_shutdown:
                                waiting.clear()
    
                            else:
                                critical_waiting = [
                                    item for item in waiting if item[0] == 0
                                ]
    
                                medium_waiting = [
                                    item for item in waiting if item[0] != 0
                                ]
    
                                if critical_waiting:
                                    selected = max(
                                        critical_waiting,
                                        key=lambda item: item[1]
                                    )
                                elif medium_waiting:
                                    selected = max(
                                        medium_waiting,
                                        key=lambda item: item[1]
                                    )
                                else:
                                    selected = None
    
                                waiting.clear()
    
                                if selected is not None:
                                    start_alert(selected)
    
                            final_selected = True
    
                        if stopping and final_selected and current is None:
                            break
    
            critical_prep_worker = threading.Thread(
                target=preparation_worker,
                args=(critical_prep_queue,),
                daemon=True
            )

            normal_prep_worker = threading.Thread(
                target=preparation_worker,
                args=(normal_prep_queue,),
                daemon=True
            )

            worker = threading.Thread(
                target=audio_worker,
                daemon=True
            )

            critical_prep_worker.start()
            normal_prep_worker.start()
            worker.start()

            first_frame = next(frames, None)
            st.write("DEBUG - First frame available:", first_frame is not None)

            def replay_frames():
                if first_frame is not None:
                    yield first_frame
                yield from frames


            def paced_frames(source_frames):
                start_time = None
                first_video_time = None
                frame_count = 0

                for t, img in source_frames:
                    if start_time is None:
                        start_time = time.perf_counter()
                        first_video_time = t

                    target = max(0, t - first_video_time)
                    elapsed = time.perf_counter() - start_time

                    if target > elapsed:
                        time.sleep(target - elapsed)
                    
                    if start_time == time.perf_counter():
                        st.write("DEBUG: first paced frame yielded")

                    frame_count += 1
                    if frame_count == 1:
                        print("DEBUG: paced_frames yielded its first frame")   
                    yield t, img

            def display_stream_frame(n, record, proposed_img, baseline_img):
                event_time = time.perf_counter()

                stream_ph1.image(baseline_img)
                stream_ph2.image(proposed_img)

                stream_msg1.markdown(
                    f"t = {record['t']} s  \n"
                    + (
                        f"**Says:** {record['baseline_msg']}"
                        if record["baseline_msg"]
                        else "_silent_"
                    )
                )

                alerts = record.get("proposed_alerts", [])

                if alerts:
                    alert_text = "\n\n".join(
                        f"**{a['level'].upper()}:** {a['message']}"
                        for a in alerts
                    )
                    stream_msg2.markdown(
                        f"t = {record['t']} s  \n{alert_text}"
                    )
                   
                    alerts_to_speak = alerts

                    if any(a.get("level") == "critical" for a in alerts):
                        alerts_to_speak = [
                            a for a in alerts
                            if a.get("level") == "critical"
                        ]

                    for alert in alerts_to_speak:
                        message = alert.get("message", "")
                        level = alert.get("level", "medium")

                        if not message:
                            continue

                        enqueue_time = time.perf_counter()

                        payload = {
                            "frame": record["frame"],
                            "video_time": record["t"],
                            "tid": alert.get("tid"),
                            "message": message,
                            "level": level,
                            "event_time": event_time,
                            "enqueue_time": enqueue_time
                        }

                        try:
                            item = (
                                priority_map.get(level, 1),
                                time.perf_counter_ns(),
                                payload
                            )

                            if level == "critical":
                                critical_prep_queue.put_nowait(item)
                            else:
                                normal_prep_queue.put_nowait(item)

                        except queue.Full:
                            skipped_audio.append({
                                "frame": record["frame"],
                                "video_time": record["t"],
                                "tid": alert.get("tid"),
                                "message": message,
                                "reason": "Preparation queue full"
                            })

                elif record["proposed_msg"]:
                    stream_msg2.markdown(
                        f"t = {record['t']} s  \n"
                        f"**Says ({record['proposed_level']}):** "
                        f"{record['proposed_msg']}"
                    )
                else:
                    stream_msg2.markdown(
                        f"t = {record['t']} s  \n_silent_"
                    )

            records, imgs_p, imgs_b = [], [], []

            try:
                records, imgs_p, imgs_b = run(
                    paced_frames(replay_frames()),
                    detector,
                    cfg,
                    max_frames=max_frames,
                    progress=update_progress,
                    on_frame=display_stream_frame
                )
            
                st.write("DEBUG records:", len(records))
                st.write("DEBUG proposed images:", len(imgs_p))
                st.write("DEBUG baseline images:", len(imgs_b))
            finally:
                shutdown_requested.set()

                critical_prep_queue.put(None)
                normal_prep_queue.put(None)

                critical_prep_queue.join()
                normal_prep_queue.join()

                critical_prep_worker.join()
                normal_prep_worker.join()

                prepared_queue.put((
                    99,
                    time.perf_counter_ns(),
                    None
                ))

                prepared_queue.join()
                worker.join()

        status.success(f"Processing completed: {len(records)} frames.")

        st.session_state["result"] = {
            "records": records,
            "prop": imgs_p,
            "base": imgs_b,
            "dt": cfg.dt,
            "stream_audio_log": audio_log,
            "skipped_audio": skipped_audio
        }

    except Exception as e:
        st.exception(e)

res = st.session_state.get("result")
if not res:
    st.info("Choose a source in the sidebar and press Process.")
    st.stop()

records = res["records"]
imgs_p = res["prop"]
imgs_b = res["base"]
dt = res["dt"]

n = min(len(records), len(imgs_p), len(imgs_b))

if n == 0:
    st.error("No complete frames are available to display. Please process the sequence again.")
    st.stop()

if n != len(records) or n != len(imgs_p) or n != len(imgs_b):
    st.warning(
        f"Frame data mismatch: records={len(records)}, "
        f"proposed images={len(imgs_p)}, baseline images={len(imgs_b)}. "
        f"Displaying the {n} complete frames."
    )

records = records[:n]
imgs_p = imgs_p[:n]
imgs_b = imgs_b[:n]

df = pd.DataFrame(records)

if res_audio := st.session_state.get("result", {}).get("stream_audio_log"):
    st.subheader("Real-time audio scheduler measurements")
    audio_df = pd.DataFrame(res_audio)
    st.dataframe(audio_df, hide_index=True)

    if "status" in audio_df.columns:
        st.write("Playback status counts")
        st.dataframe(
            audio_df["status"].value_counts().reset_index(),
            hide_index=True
        )

if skipped := st.session_state.get("result", {}).get("skipped_audio"):
    st.subheader("Skipped audio alerts")
    st.dataframe(pd.DataFrame(skipped), hide_index=True)

# ----------------------------------------------------------------- viewer
st.subheader("Side-by-side view")
idx = st.slider("Frame", 0, n - 1, 0, key="frame_idx")
c1, c2 = st.columns(2)
c1.markdown("**Baseline: announce every detection**")
c2.markdown("**Proposed: risk-aware alerts**")
ph1, ph2 = c1.empty(), c2.empty()
msg1, msg2 = c1.empty(), c2.empty()


def show(i):
    ph1.image(imgs_b[i])
    ph2.image(imgs_p[i])
    r = records[i]

    msg1.markdown(
        f"t = {r['t']} s  \n"
        + (f"**Says:** {r['baseline_msg']}" if r["baseline_msg"] else "_silent_")
    )

    alerts = r.get("proposed_alerts", [])

    if alerts:
        alert_text = "\n\n".join(
            f"**{a['level'].upper()}:** {a['message']}"
            for a in alerts
        )
        msg2.markdown(f"t = {r['t']} s  \n{alert_text}")
    elif r["proposed_msg"]:
        msg2.markdown(
            f"t = {r['t']} s  \n**Says ({r['proposed_level']}):** {r['proposed_msg']}"
        )
    else:
        msg2.markdown(f"t = {r['t']} s  \n_silent_")


show(idx)

b1, b2, b3 = st.columns([1, 1, 2])

if b1.button("Play from this frame"):
    for i in range(idx, n):
        show(i)
        time.sleep(max(dt, 0.05))

if b2.button("Automatic audio replay"):
    st.info("Starting automatic audio replay...")
    spoken_count, playback_log, skipped_alerts = play_alerts_automatically(records, idx, dt)

    st.success(f"Automatic replay completed. Alerts spoken: {spoken_count}")

    if playback_log:
        st.subheader("Automatic audio playback measurements")
        playback_df = pd.DataFrame(playback_log)
        st.dataframe(playback_df, hide_index=True)

        st.metric(
            "Average audio playback duration (ms)",
            round(playback_df["playback_duration_ms"].mean(), 2)
        )

    if skipped_alerts:
        st.warning(f"Alerts not synthesized: {len(skipped_alerts)}")
        st.dataframe(pd.DataFrame(skipped_alerts), hide_index=True)

# Build a flat list of speakable items: one entry per individual alert.
# Each item is (t, level, message) so the selector shows every alert separately,
# including frames that contain more than one alert.
# Older records that have only proposed_msg (no proposed_alerts list) are included
# via the fallback branch so backward compatibility is preserved.
_speakable = []
for r in records:
    alerts = r.get("proposed_alerts") or []
    if alerts:
        for a in alerts:
            if a.get("message"):
                _speakable.append((r["t"], a.get("level", "medium"), a["message"]))
    elif r.get("proposed_msg"):
        _speakable.append((r["t"], r.get("proposed_level", "medium"), r["proposed_msg"]))

if _speakable:
    pick = st.selectbox(
        "Speak a proposed alert",
        range(len(_speakable)),
        format_func=lambda k: (
            f"t={_speakable[k][0]}s  [{_speakable[k][1].upper()}]  {_speakable[k][2]}"
        ),
    )
    text = _speakable[pick][2]
    s1, s2 = st.columns(2)
    if s1.button("Speak with computer voice (offline)"):
        try:
            wav = synth_wav(text)
            try:
                st.audio(wav, format="audio/wav", autoplay=True)
            except TypeError:                      # older Streamlit without autoplay
                st.audio(wav, format="audio/wav")
        except Exception as e:
            st.error("Computer voice failed. Install it with:  python -m pip install pyttsx3\n\n"
                     f"Details: {e}")
    with s2:
        st.caption("Browser voice (may be silent in some setups)")
        embed_html(
            f"""<button style="font-size:15px;padding:6px 14px" onclick="speechSynthesis.cancel();
            speechSynthesis.speak(new SpeechSynthesisUtterance({json.dumps(text)}))">
            Speak in browser</button>""", 50)

# ----------------------------------------------------------------- metrics
st.subheader("Summary")
summary = summarize(records, dt)
m1, m2 = st.columns(2)
m1.dataframe(pd.DataFrame(summary.items(), columns=["metric", "value"]), hide_index=True)
with m2:
    chart = df.set_index("t")[["top_risk"]]
    st.caption("Highest risk score in each frame")
    st.line_chart(chart)

st.subheader("Alert timeline")
t1, t2 = st.columns(2)
t1.caption("Baseline announcements")
t1.dataframe(df[df.baseline_msg != ""][["t", "baseline_msg"]], hide_index=True)

# Build a flat per-alert table: one row per individual alert across all frames.
# proposed_alerts (list-of-dicts) is the primary source; proposed_msg is the
# fallback for older records that pre-date multi-alert support.
_alert_rows = []
for r in records:
    alerts = r.get("proposed_alerts") or []
    if alerts:
        for a in alerts:
            if a.get("message"):
                _alert_rows.append({
                    "t":           r["t"],
                    "track_id":    a.get("tid"),
                    "class":       a.get("class", ""),
                    "severity":    a.get("level", ""),
                    "distance_m":  a.get("distance_m"),
                    "direction":   a.get("direction", ""),
                    "risk":        a.get("risk"),
                    "message":     a["message"],
                })
    elif r.get("proposed_msg"):
        # Legacy record: flatten the single compatibility fields.
        _alert_rows.append({
            "t":          r["t"],
            "track_id":   r.get("alert_track_id"),
            "class":      "",
            "severity":   r.get("proposed_level", ""),
            "distance_m": r.get("top_dist_m"),
            "direction":  "",
            "risk":       r.get("top_risk"),
            "message":    r["proposed_msg"],
        })

t2.caption("Proposed alerts (every individual alert)")
if _alert_rows:
    _alert_df = pd.DataFrame(_alert_rows)          # already chronological (records order)
    t2.dataframe(_alert_df, hide_index=True)
else:
    t2.info("No proposed alerts in this clip.")

st.download_button("Download per-frame log (CSV)", df.to_csv(index=False).encode("utf-8"),
                   file_name="alert_log.csv", mime="text/csv")
if _alert_rows:
    st.download_button(
        "Download individual alert log (CSV)",
        pd.DataFrame(_alert_rows).to_csv(index=False).encode("utf-8"),
        file_name="alert_log_individual.csv",
        mime="text/csv",
    )

with st.expander("What this demo does and does not show"):
    st.markdown(
        "- Distances come from a calibrated known-size cue (person 1.69 m, car 1.49 m) with a Kalman filter; "
        "KITTI validation: about 77% of pedestrian estimates within +/-10% at 5-40 m.\n"
        "- When an object's feet leave the frame the height cue saturates, so a width-based fallback is used. "
        "**That fallback is not validated yet.**\n"
        "- Risk weights and thresholds are design parameters, not tuned on test data.\n"
        "- Alert counts on one clip are not a result. Report them over many annotated clips.\n"
        "- Classes without a calibrated size (poles, barriers, bicycles) are not handled.")
