"""Road photo upload view. Only the FastAPI server runs inference."""
import hashlib
import io
import os

import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

API = os.getenv("ROADSAFE_API_URL", "http://127.0.0.1:8000").rstrip("/")


def render_detection(refresh):
    st.title("Detect damage")
    st.caption("Upload a road photo to compare the original with the model's predictions.")
    photo = st.file_uploader("Road photograph", type=["jpg", "jpeg", "png", "webp"],
                             help="JPEG, PNG or WebP up to 10 MB.")
    if not photo:
        st.session_state.pop("analysis_result", None)
        return
    if photo.size > 10 * 1024 * 1024:
        st.error("Choose a photo up to 10 MB.")
        return
    data = photo.getvalue()
    try:
        with Image.open(io.BytesIO(data)) as im:
            preview = ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Unable to read this photo. Choose a valid JPEG, PNG or WebP.")
        return

    key = hashlib.sha256(data).hexdigest()
    with st.expander("Optional GPS coordinates"):
        st.caption("The camera's embedded GPS takes priority. Leave both fields empty if unknown.")
        a, b = st.columns(2)
        lat = a.number_input("Latitude", -90.0, 90.0, value=None, format="%.7f", key="lat"+key)
        lng = b.number_input("Longitude", -180.0, 180.0, value=None, format="%.7f", key="lng"+key)
    st.caption("FastAPI saves the photo and predictions. Geotagged detections appear in the original database map.")
    confirmed = st.checkbox("Add this photo to Bengaluru GPS. I confirm it was taken in Bengaluru with genuine camera GPS.",
                            value=False, key="confirm"+key,
                            help="Shares a preview and camera location on the dashboard. Manual and simulated locations are excluded.")
    signature = (key, lat, lng, confirmed)
    if st.session_state.get("analysis_result", {}).get("key") != signature:
        st.session_state.pop("analysis_result", None)
    result = st.session_state.get("analysis_result")
    if st.button("Detect damage", type="primary", disabled=result is not None):
        if (lat is None) != (lng is None):
            st.error("Enter both coordinates or leave both blank.")
        else:
            fields = {} if lat is None else {"lat": lat, "lng": lng}
            fields["confirm_bengaluru"] = confirmed
            try:
                with st.spinner("Analysing road photo..."):
                    response = requests.post(API + "/detect", data=fields,
                                             files={"file": (photo.name, data, photo.type)},
                                             timeout=(5, 120))
                    response.raise_for_status()
                    payload = response.json()
                    result = {"key": signature, "payload": payload}
                    st.session_state.analysis_result = result
                    refresh()
                    st.rerun()
            except requests.HTTPError as exc:
                try:
                    detail = exc.response.json()["detail"]
                except (KeyError, ValueError):
                    detail = "The detection service returned an error."
                st.error(str(detail))
            except requests.Timeout:
                st.error("Detection timed out. Check the dashboard before resubmitting.")
            except (requests.RequestException, ValueError):
                st.error("Cannot reach the detection API. Check that FastAPI is running.")

    left, right = st.columns(2)
    left.subheader("Original photo")
    left.image(preview, width="stretch")
    right.subheader("Annotated photo")
    if result is None:
        right.info("Run detection to see labelled boxes and confidence scores.")
        return
    payload = result["payload"]
    if "map_status" in payload:
        if payload.get("map_saved"):
            st.success(payload["map_status"])
        else:
            st.warning(payload["map_status"])
    if "image" not in result:
        try:
            image = requests.get(API + payload["annotated_image_url"], timeout=(5, 30))
            image.raise_for_status()
            with Image.open(io.BytesIO(image.content)) as check:
                check.verify()
            result["image"] = image.content
        except (requests.RequestException, OSError, KeyError):
            right.warning("Could not retrieve the annotated image.")
            right.button("Retry image")
    if "image" in result:
        right.image(result["image"], width="stretch")
        right.download_button("Download annotated photo", result["image"],
                              file_name="RoadSafe-"+key[:10]+".jpg", mime="image/jpeg")
    detections = payload["detections"]
    a, b, c = st.columns(3)
    a.metric("Detections", len(detections))
    for col, label, field in [(b, "Latitude", "lat"), (c, "Longitude", "lng")]:
        value = payload.get(field)
        col.metric(label, "Unavailable" if value is None else f"{value:.7f}")
    if not payload["gps_found"]:
        st.caption("No GPS coordinates available. This photo is excluded from the map.")
    else:
        st.caption("Coordinates indicate camera position. Damage locations are approximate.")
    if not detections:
        st.info("No damage detected above the model threshold.")
        return
    st.subheader("Predictions")
    st.dataframe(pd.DataFrame([{
        "Damage class": d["class"].replace("_", " ").capitalize(),
        "Confidence": f"{d['confidence']:.1%}",
        "Severity": d["severity"].capitalize(),
    } for d in detections]), hide_index=True, width="stretch")
