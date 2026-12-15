"""Tight person boxes from SAM3 masks, for the review agent's ``framewise_refine_boxes`` (stdlib only).

The app's boxes (AniRef on the first frame, the tracker on Target frames) are often too big or off the person. A box
that fits is the bounding box of the person's own pixels, so this module works on masks, never on detector boxes:

* ``Mask``: one binary mask (raw 8-bit grey bytes, as ffmpeg decodes a PNG); ``components`` finds its connected blobs
  from row runs (C-speed ``re`` scans, union-find over runs), so a 1280x720 mask takes milliseconds.
* ``main_box``: the box of a mask's real blobs (specks under a share of the largest blob dropped, optionally only the
  blobs touching a region: a box prompt can bleed into the next person).
* ``decide``: one target (an app box, a rough box or a point) against two SAM3 readings of the same frame: the
  person detector's instances (text prompt "person", one mask per person) and the box/point prompt's mask (SAM's
  decoder asked to segment what the target holds). When both name the same person the box is ``high`` confidence;
  when only one found someone, ``medium``; when they disagree, ``low`` with the other reading as an alternative.

Coordinates are image pixels of the masks; the caller scales to the packet's ``image_size``.
"""
import re

ON = re.compile(rb'[\x80-\xff]+')
BITS = bytes(1 if value >= 128 else 0 for value in range(256))  # one bit per pixel for whole-mask overlaps

AGREE_IOU = 0.6          # detector instance and prompt mask are one person
FULLER_INSIDE = 0.85     # the prompt mask lies inside the instance: the instance is the fuller reading (box too small)
OWN_INSIDE = 0.5         # an instance belongs to the target when this share of it lies inside the target box...
OWN_IOU = 0.3            # ...or it overlaps the target box this much
TWO_INSIDE = 0.7         # an instance mostly inside the target box counts as a person in it
TWO_MIN_SHARE = 0.12     # ...when it is at least this share of the target box (not a hand or a face in a poster)
TINY_SHARE = 0.08        # a refined box under this share of the old one is probably a part (a head, a hand)
EDGE_NEAR = 0.06         # an old box this close to a frame edge (share of the frame) holds a person cut by the frame there
EDGE_LOST = 0.1          # a fit that stops this far from that edge lost the rest of the person (SAM took the hair or head)
TIGHT_IOU = 0.9          # the old box already fits
SPECK_SHARE = 0.01       # blobs under this share of the largest are specks (legs below a railing or a subtitle are not)


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def inside(inner, outer):
    """Share of ``inner``'s area that lies inside ``outer``."""
    return intersection(inner, outer) / max(1e-6, area(inner))


def union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def grow(box, share, size):
    """``box`` grown by ``share`` of its width/height on each side, kept inside ``size`` (width, height)."""
    dx, dy = (box[2] - box[0]) * share, (box[3] - box[1]) * share
    return [max(0.0, box[0] - dx), max(0.0, box[1] - dy), min(float(size[0]), box[2] + dx), min(float(size[1]), box[3] + dy)]


class Mask:
    """A binary mask: ``raw`` is width*height grey bytes, on where >= 128."""

    def __init__(self, raw, width, height):
        if len(raw) < width * height:
            raise ValueError(f'mask has {len(raw)} bytes, {width}x{height} needs {width * height}')
        self.raw, self.width, self.height = raw, width, height
        self._components = None
        self._bits = None

    def bits(self):
        """The mask as one big integer, one set bit per pixel that is on (overlaps in C time, no imaging library)."""
        if self._bits is None:
            self._bits = int.from_bytes(self.raw[:self.width * self.height].translate(BITS), 'big')
        return self._bits

    def share_inside(self, other):
        """Share of this mask's pixels that ``other`` also covers (same size), or None when the sizes differ."""
        if (other.width, other.height) != (self.width, self.height):
            return None
        mine = self.bits().bit_count()
        return (self.bits() & other.bits()).bit_count() / mine if mine else 0.0

    def at(self, x, y):
        x, y = int(x), int(y)
        return 0 <= x < self.width and 0 <= y < self.height and self.raw[y * self.width + x] >= 128

    def components(self):
        """Connected blobs (8-connectivity): ``[{xyxy, area}]``, largest first. ``xyxy`` is exclusive at the far edge."""
        if self._components is not None:
            return self._components
        parent = []

        def find(label):
            while parent[label] != label:
                parent[label] = parent[parent[label]]
                label = parent[label]
            return label

        runs, previous = [], []
        width = self.width
        for y in range(self.height):
            current = []
            for match in ON.finditer(self.raw, y * width, (y + 1) * width):
                start, end = match.start() - y * width, match.end() - y * width
                label = None
                for p_start, p_end, p_label in previous:
                    if p_start <= end and start <= p_end:  # touching, diagonals included
                        root = find(p_label)
                        if label is None:
                            label = root
                        elif root != label:
                            parent[root] = label
                if label is None:
                    label = len(parent)
                    parent.append(label)
                current.append((start, end, label))
                runs.append((y, start, end, label))
            previous = current
        blobs = {}
        for y, start, end, label in runs:
            root = find(label)
            blob = blobs.get(root)
            if blob is None:
                blobs[root] = [start, y, end, y + 1, end - start]
            else:
                blob[0], blob[1], blob[2], blob[3] = min(blob[0], start), min(blob[1], y), max(blob[2], end), max(blob[3], y + 1)
                blob[4] += end - start
        self._components = sorted(({'xyxy': [float(b[0]), float(b[1]), float(b[2]), float(b[3])], 'area': b[4]} for b in blobs.values()),
                                  key=lambda item: -item['area'])
        return self._components


def main_box(mask, within=None, speck=SPECK_SHARE):
    """``{xyxy, area, parts}`` of the mask's real blobs, or None when the mask is empty (or nothing touches ``within``)."""
    blobs = mask.components()
    if within is not None:
        blobs = [blob for blob in blobs if intersection(blob['xyxy'], within) > 0]
    if not blobs:
        return None
    largest = blobs[0]['area']
    kept = [blob for blob in blobs if blob['area'] >= max(4, speck * largest)]
    return {'xyxy': union_box([blob['xyxy'] for blob in kept]), 'area': sum(blob['area'] for blob in kept), 'parts': len(kept)}


def owners(instances, app_boxes):
    """For each instance, the index of the app box it overlaps most (IoU >= 0.1), else None: one person, one box."""
    result = []
    for instance in instances:
        scores = [(iou(instance['xyxy'], box), index) for index, box in enumerate(app_boxes)]
        best = max(scores, default=(0.0, None))
        result.append(best[1] if best[0] >= 0.1 else None)
    return result


def lost_edges(old, new, size):
    """Frame edges the old box reached and the new one stops well short of: a person cut by the frame continues to that
    edge, so a fit that ends far from it holds only a part (the hair, a head seen from behind)."""
    width, height = size
    near_w, near_h, lost_w, lost_h = EDGE_NEAR * width, EDGE_NEAR * height, EDGE_LOST * width, EDGE_LOST * height
    lost = []
    if old[0] <= near_w and new[0] > lost_w:
        lost.append('left')
    if old[1] <= near_h and new[1] > lost_h:
        lost.append('top')
    if old[2] >= width - near_w and new[2] < width - lost_w:
        lost.append('right')
    if old[3] >= height - near_h and new[3] < height - lost_h:
        lost.append('bottom')
    return lost


def decide(target, instances, prompt, *, owner_of=None, index=None, point=None, size=None):
    """Choose the box of the person ``target`` means.

    ``target``: the old or rough box (``xyxy``) or None for a point; ``instances``: the person detector's
    ``[{xyxy, area, score, mask?}]``; ``prompt``: the box/point prompt's ``{xyxy, area, mask?}`` or None; ``owner_of``: per
    instance the app box it belongs to (``owners``), ``index`` the target's own place among those boxes; ``point``:
    ``(x, y)`` on the person (an instance is theirs only if its mask holds the point); ``size``: the image's
    (width, height), for the frame-edge check of a fit only one reading supports.

    Returns ``{xyxy, confidence, source, alternatives, people_inside, warnings}`` (``xyxy`` None when nothing was found).
    """
    owner_of = owner_of or [None] * len(instances)
    warnings, alternatives = [], []
    if point is not None:
        # The person under the point: their mask holds it (a box would also hold a neighbour's arm reaching across).
        own = [item for item in instances if (item['mask'].at(*point) if item.get('mask') is not None else
                                              item['xyxy'][0] <= point[0] <= item['xyxy'][2] and item['xyxy'][1] <= point[1] <= item['xyxy'][3])]
    elif target is not None:
        own = [item for item, owner in zip(instances, owner_of) if owner in (None, index)
               and (inside(item['xyxy'], target) >= OWN_INSIDE or iou(item['xyxy'], target) >= OWN_IOU
                    or inside(target, item['xyxy']) >= FULLER_INSIDE)]  # the old box only covered part of this person
    else:
        own = []
    people_inside = []
    if target is not None:
        people_inside = [item['xyxy'] for item in instances
                         if inside(item['xyxy'], target) >= TWO_INSIDE and area(item['xyxy']) >= TWO_MIN_SHARE * area(target)]

    def closeness(item):
        reference = prompt['xyxy'] if prompt else target
        return (iou(item['xyxy'], reference) if reference else 0.0, item.get('score', 0.0))
    best = max(own, key=closeness) if own else None

    def fuller(small, large):
        """``large`` holds ``small``: by pixels when both have masks (a child in front of an adult lies inside the adult's
        box but not inside the adult's mask), else by boxes."""
        if small.get('mask') is not None and large.get('mask') is not None:
            share = small['mask'].share_inside(large['mask'])
            if share is not None:
                return share >= FULLER_INSIDE
        return inside(small['xyxy'], large['xyxy']) >= FULLER_INSIDE

    if best and prompt:
        same = iou(best['xyxy'], prompt['xyxy'])
        if same >= AGREE_IOU or fuller(prompt, best):
            chosen, confidence, source = best['xyxy'], 'high', 'person detector and the box prompt found the same person'
        elif inside(best['xyxy'], prompt['xyxy']) >= FULLER_INSIDE:  # by boxes: a prompt that took background has no person pixels
            chosen, confidence, source = best['xyxy'], 'medium', 'person detector (the box prompt also took background or another person)'
            alternatives.append({'xyxy': prompt['xyxy'], 'from': 'box prompt'})
        else:
            reference = target or prompt['xyxy']
            if iou(best['xyxy'], reference) >= iou(prompt['xyxy'], reference):
                chosen, source = best['xyxy'], 'person detector; the box prompt found someone or something else'
                alternatives.append({'xyxy': prompt['xyxy'], 'from': 'box prompt'})
            else:
                chosen, source = prompt['xyxy'], 'box prompt; the person detector found someone else here'
                alternatives.append({'xyxy': best['xyxy'], 'from': 'person detector'})
            confidence = 'low'
    elif best:
        chosen, confidence, source = best['xyxy'], 'medium', 'person detector only'
    elif prompt:
        chosen, confidence, source = prompt['xyxy'], 'medium', 'box prompt only: the person detector did not find this person'
    else:
        return {'xyxy': None, 'confidence': 'none', 'source': 'nothing found', 'alternatives': [], 'people_inside': people_inside,
                'warnings': ['Neither SAM3 reading found a person here: leave the box as it is, or look before changing it.']}

    if target is not None and area(chosen) < TINY_SHARE * area(target):
        warnings.append('Much smaller than the old box: maybe only a part of the person (a head, a hand) was found. Look before applying.')
        confidence = 'low'
    elif target is not None and size is not None and confidence == 'medium' and lost_edges(target, chosen, size):
        edges = ' and '.join(lost_edges(target, chosen, size))
        warnings.append(f'The old box reaches the frame\'s {edges} edge but this fit stops well short of it, and only one reading found the '
                        'person: SAM often takes only the hair or the head of a person seen from behind. Look (verify=true) before applying.')
        confidence = 'low'
    if len(people_inside) >= 2:
        warnings.append(f'{len(people_inside)} people lie inside this box: one box is one person. Split it (people_inside) instead of shrinking it.')
    return {'xyxy': chosen, 'confidence': confidence, 'source': source, 'alternatives': alternatives,
            'people_inside': people_inside if len(people_inside) >= 2 else [], 'warnings': warnings}


def finish(box, *, pad, size, scale):
    """Pad by ``pad`` (share of the box's width/height, at least one pixel), clamp to the image, scale to the packet."""
    padded = grow(box, pad, size) if pad > 0 else list(box)
    if pad > 0:
        padded = [max(0.0, min(padded[0], box[0] - 1)), max(0.0, min(padded[1], box[1] - 1)),
                  min(float(size[0]), max(padded[2], box[2] + 1)), min(float(size[1]), max(padded[3], box[3] + 1))]
    return [round(value * scale, 1) for value in padded]


def at_edges(box, size, margin=2.0):
    """Which image edges the box touches (the person is cut by the frame there)."""
    edges = [name for name, hit in (('left', box[0] <= margin), ('top', box[1] <= margin),
                                    ('right', box[2] >= size[0] - margin), ('bottom', box[3] >= size[1] - margin)) if hit]
    return edges
