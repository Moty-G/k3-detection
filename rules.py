import config


def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def is_inside(point, x1, y1, x2, y2):
    x, y = point
    return x1 <= x <= x2 and y1 <= y <= y2


def _helmet_zone(person_box):
    x1, y1, x2, y2 = person_box
    height = y2 - y1
    return x1, y1 - height * 0.1, x2, y1 + height * config.HELMET_ZONE_RATIO


def _vest_zone(person_box):
    x1, y1, x2, y2 = person_box
    height = y2 - y1
    return x1, y1 + height * config.VEST_ZONE_TOP, x2, y1 + height * config.VEST_ZONE_BOTTOM


def has_helmet(person_box, helmets):
    zx1, zy1, zx2, zy2 = _helmet_zone(person_box)
    return any(is_inside(box_center(h["box"]), zx1, zy1, zx2, zy2) for h in helmets)


def has_vest(person_box, vests):
    zx1, zy1, zx2, zy2 = _vest_zone(person_box)
    return any(is_inside(box_center(v["box"]), zx1, zy1, zx2, zy2) for v in vests)


def _match_ppe_one_to_one(persons, items, zone_fn):
    candidates = []
    for p_idx, person in enumerate(persons):
        zx1, zy1, zx2, zy2 = zone_fn(person["box"])
        zcx, zcy = (zx1 + zx2) / 2, (zy1 + zy2) / 2
        norm = max(zx2 - zx1, zy2 - zy1, 1.0)
        for i_idx, item in enumerate(items):
            cx, cy = box_center(item["box"])
            if is_inside((cx, cy), zx1, zy1, zx2, zy2):
                dist = ((cx - zcx) ** 2 + (cy - zcy) ** 2) ** 0.5 / norm
                candidates.append((dist, p_idx, i_idx))

    candidates.sort(key=lambda entry: entry[0])
    matched_persons, used_items = set(), set()
    for _, p_idx, i_idx in candidates:
        if p_idx not in matched_persons and i_idx not in used_items:
            matched_persons.add(p_idx)
            used_items.add(i_idx)
    return matched_persons


def get_reason(missing_helmet, missing_vest):
    if missing_helmet and missing_vest:
        return "no_both"
    if missing_helmet:
        return "no_helmet"
    if missing_vest:
        return "no_vest"
    return None


def evaluate_ppe(detections, required_ppe):
    persons = [d for d in detections if d["class_name"] == config.PERSON_CLASS]
    helmets = [d for d in detections if d["class_name"] == config.HELMET_CLASS]
    vests = [d for d in detections if d["class_name"] == config.VEST_CLASS]

    with_helmet = _match_ppe_one_to_one(persons, helmets, _helmet_zone) if "helmet" in required_ppe else set()
    with_vest = _match_ppe_one_to_one(persons, vests, _vest_zone) if "vest" in required_ppe else set()

    workers = []
    for idx, person in enumerate(persons):
        missing_helmet = "helmet" in required_ppe and idx not in with_helmet
        missing_vest = "vest" in required_ppe and idx not in with_vest
        reason = get_reason(missing_helmet, missing_vest)
        workers.append({
            "box": person["box"],
            "track_id": person["track_id"],
            "status": "unsafe" if reason else "safe",
            "reason": reason,
            "confidence": person["confidence"],
        })
    return workers


def update_temporal(workers, video_time, state, confirm_sec, cooldown_sec, max_gap_sec=1.5):
    new_violations = []
    for worker in workers:
        track_id = worker["track_id"]
        if track_id is None:
            continue
        info = state.setdefault(track_id, {"unsafe_since": None, "cooldown_until": -1.0, "last_seen": None})

        if info["last_seen"] is not None and (video_time - info["last_seen"]) > max_gap_sec:
            info["unsafe_since"] = None
        info["last_seen"] = video_time

        if worker["status"] != "unsafe":
            info["unsafe_since"] = None
            continue
        if info["unsafe_since"] is None:
            info["unsafe_since"] = video_time

        confirmed = video_time - info["unsafe_since"] >= confirm_sec
        if confirmed and video_time >= info["cooldown_until"]:
            info["cooldown_until"] = video_time + cooldown_sec
            new_violations.append(worker)
    return new_violations
