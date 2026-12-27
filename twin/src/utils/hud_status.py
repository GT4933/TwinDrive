"""Presentation of guidance evidence. No physical measurement source exists yet."""
import cv2


_REASON = {
    "weak_local_support": "Weak target support",
    "unanchored_branch": "No connected near corridor",
    "separating_marking": "Marking separates target",
    "conflicting_branch": "Conflicting corridor evidence",
    "truncated_branch": "Short off-axis corridor",
    "outside_measurement_region": "Outside distance estimation range",
    "unstable_pair": "Lane width inconsistent",
    "unmeasurable_prior_pair": "Prior width unavailable for distance",
    "invalid_scale": "Invalid distance scale",
    "pending_transition": "Waiting for consistent frames",
    "corridor_conflict": "Conflicting guidance targets",
    "disconnected_corridor": "Road support disconnected",
    "shallow_corridor": "Insufficient road depth",
    "narrow_target": "Road support too narrow",
    "empty": "No usable road region",
    "small_component": "Road region too small",
    "fragmented": "Road region fragmented",
    "unsupported_centroid": "Road centre unsupported",
    "displaced": "Road region too far off axis",
    "short": "Road region too short",
    "width": "Road width outside limits",
    "gaps": "Gaps in road region",
    "center_support": "Weak support near camera axis",
    "width_jump": "Abrupt road width change",
    "offset_limit": "Target outside guidance limits",
}
_EVIDENCE = {
    "paired": "Width from two fitted boundaries",
    "nominal": "Assumed lane width",
    "recent_pair": "Width from a recent pair",
    "ego_edges": "Recovered using ego region edges",
    "road_edges": "Recovered using road region edges",
    "ego_centroid": "Centre of predicted ego region",
    "road_centroid": "Centre of predicted road region",
}


def guidance_status(data):
    """Derive a qualitative evidence tier and display fields from this frame only."""
    mode = data["mode"]
    source = data.get("offset_source")
    if mode in ("NO_DETECTION", "DRIVABLE_AREA_ONLY"):
        title = "No detection" if mode == "NO_DETECTION" else "Road only"
        reason = data.get("guidance_rejection") or data.get("fallback_rejections", {}).get("road")
        detail = _REASON.get(reason, "No supported target")
        confidence, status = "none", "unavailable"
    else:
        title = {"EGO_LANE_FALLBACK": "Ego fallback",
                 "UNMARKED_CORRIDOR_FALLBACK": "Road fallback"}.get(mode)
        if title is None:
            title = "Two boundaries" if source == "paired" else "One boundary"
        status = "estimated" if data["offset_cm"] is not None else "pixel_only"
        confidence = "moderate" if source == "paired" and status == "estimated" else "low"
        detail = _REASON.get(data.get("offset_unavailable_reason"),
                             _EVIDENCE.get(source, "Image target"))
    return dict(guidance_source=title, guidance_detail=detail,
                guidance_confidence=confidence, offset_status=status)


def offset_label(data):
    if data.get("offset_cm") is not None:
        return f"Est. {data['offset_cm']:.1f} cm  {data['direction']}"
    if data.get("offset_px") is not None:
        return f"Target {abs(data['offset_px']):.1f} px  {data['direction']}"
    return "Guidance unavailable"


def draw_panel(image, data, fps):
    """Keep the status panel inside the top portion of the original frame."""
    h, w = image.shape[:2]
    scale = min(1., w / 420, h / 220)
    status = guidance_status(data)
    tier = status["guidance_confidence"]
    accent = {"moderate": (157, 235, 85), "low": (78, 196, 255), "none": (164, 161, 255)}[tier]
    white, muted = (250, 249, 245), (201, 187, 168)
    def point(x, y):
        return round(x * scale), round(y * scale)

    def label(text, x, y, size, tint, *, right=False, limit=365):
        font = cv2.FONT_HERSHEY_SIMPLEX
        size *= scale
        length = cv2.getTextSize(text, font, size, 1)[0][0]
        if length > limit * scale:
            size *= limit * scale / length
            length = cv2.getTextSize(text, font, size, 1)[0][0]
        origin = point(x, y)
        if right:
            origin = (origin[0] - length, origin[1])
        cv2.putText(image, text, origin, font, size, tint, 1, cv2.LINE_AA)

    cv2.rectangle(image, point(10, 10), point(410, 105), (26, 19, 12), -1)
    cv2.rectangle(image, point(10, 10), point(14, 105), accent, -1)
    label(status["guidance_source"], 25, 31, .54, accent, limit=186)
    label("Fit confidence " + tier, 397, 30, .43, accent, right=True, limit=176)
    label(offset_label(data), 25, 56, .62, white)
    label(status["guidance_detail"], 25, 76, .44, muted)
    label("Uncalibrated", 25, 96, .42, muted, limit=155)
    label(f"Model {fps:.1f} FPS", 397, 96, .42, muted, right=True, limit=190)
