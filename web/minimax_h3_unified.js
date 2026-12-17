import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "MiniMaxH3Unified";
const IMAGE_SLOTS = Array.from({ length: 9 }, (_, i) => `ref_image_${i + 1}`);
const VIDEO_SLOTS = Array.from({ length: 3 }, (_, i) => `ref_video_${i + 1}`);
const PAIRED_AUDIO_SLOTS = Array.from({ length: 3 }, (_, i) => `ref_video_audio_${i + 1}`);
const AUDIO_SLOTS = Array.from({ length: 3 }, (_, i) => `ref_audio_${i + 1}`);
const LABELS = { first_frame: "首帧", last_frame: "尾帧" };
const FILE_EXTENSIONS = {
    image: new Set(["png", "jpg", "jpeg", "webp"]),
    video: new Set(["mp4", "webm", "mov", "mkv"]),
    audio: new Set(["wav", "mp3", "flac", "ogg", "m4a", "aac"]),
};
const H3_FPS = 24;
const MIN_OUTPUT_SECONDS = 0;
const DEFAULT_DURATION_SECONDS = 124 / H3_FPS;
const TRAINED_MAX_FRAMES = 362;
const MIN_LEGACY_FRAME_VALUE = 107;
const LEGACY_MAX_FRAME_VALUE = 362;
const WORKFLOW_SCHEMA_VERSION = 23;
const MEDIA_SUBDIR = "minimax_h3_unified";
const MAX_UPLOAD_BYTES = 512 * 1024 * 1024;
const PENDING_UPLOADS = new WeakMap();

// Store only downsampled peaks, never decoded AudioBuffer objects. The old
// implementation fetched and decoded every audio file again whenever the panel
// rerendered (including while typing in prompt), which could spike browser RAM.
const WAVEFORM_CACHE = new Map();
const MAX_WAVEFORM_CACHE_ITEMS = 12;
const MAX_WAVEFORM_BYTES = 64 * 1024 * 1024;
const MAX_WAVEFORM_SECONDS = 300;
const PROMPT_EDITORS = new WeakMap();
const PROMPT_HEIGHT_PROPERTY = "minimax_h3_prompt_height";

function fileKind(file) {
    const extension = String(file?.name || "").split(".").pop().toLowerCase();
    return Object.entries(FILE_EXTENSIONS).find(([, extensions]) => extensions.has(extension))?.[0] || null;
}

function clipboardMediaFiles(clipboardData) {
    const itemFiles = Array.from(clipboardData?.items || [])
        .filter((item) => item.kind === "file")
        .map((item) => item.getAsFile?.())
        .filter(Boolean);
    return (itemFiles.length ? itemFiles : Array.from(clipboardData?.files || [])).filter(fileKind);
}

function firstOpenMediaSlot(node, state, kind) {
    const slots = kind === "image" ? IMAGE_SLOTS : kind === "video" ? VIDEO_SLOTS : AUDIO_SLOTS;
    const pending = PENDING_UPLOADS.get(state);
    return slots.find((slot) => !pending?.has(slot) && !state[slot]?.path && !linked(node, slot)) || null;
}

function widget(node, name) {
    return node.widgets?.find((item) => item.name === name);
}

function roundHalfToEven(value) {
    if (!Number.isFinite(value)) return null;
    const lower = Math.floor(value);
    const fraction = value - lower;
    const tolerance = Number.EPSILON * Math.max(1, Math.abs(value)) * 4;
    if (Math.abs(fraction - 0.5) <= tolerance) {
        return lower % 2 === 0 ? lower : lower + 1;
    }
    return Math.round(value);
}

function alignedFrameCountFromSeconds(value) {
    const seconds = Number(value);
    if (!Number.isFinite(seconds) || seconds < 0) return null;
    const rounded = roundHalfToEven(seconds * H3_FPS);
    if (!Number.isSafeInteger(rounded)) return null;
    let frameCount = Math.max(5, rounded);
    while (frameCount % 17 !== 5) frameCount += 1;
    return frameCount;
}

function videoAudioAvailability(item) {
    if (!item || typeof item !== "object") return "unknown";
    if (item.has_audio === false) return "absent";
    if (item.has_audio === true || Number(item.audio_duration) > 0) return "present";
    // Workflows saved before upload metadata included has_audio can still be
    // probed safely by the backend at execution time.
    return "unknown";
}

function setWidgetDisabled(item, disabled) {
    if (!item) return;
    item.disabled = Boolean(disabled);
    const targets = [item.inputEl, item.element, item.domElement, item.el]
        .filter((candidate, index, all) => candidate && all.indexOf(candidate) === index);
    for (const target of targets) {
        if ("disabled" in target) target.disabled = Boolean(disabled);
        target.setAttribute?.("aria-disabled", disabled ? "true" : "false");
        target.classList?.toggle("h3u-widget-disabled", Boolean(disabled));
    }
}

function syncDurationControls(node) {
    const mode = widget(node, "mode")?.value;
    const autoWidget = widget(node, "auto_length_from_audio");
    const durationWidget = widget(node, "duration");
    const autoAvailable = mode === "omni_reference";
    const autoEnabled = autoAvailable && Boolean(autoWidget?.value);

    const duration = Number(durationWidget?.value);
    if (durationWidget && (durationWidget.value === "" || !Number.isFinite(duration) || duration < MIN_OUTPUT_SECONDS)) {
        durationWidget.value = Number(DEFAULT_DURATION_SECONDS.toFixed(3));
    }

    setWidgetDisabled(autoWidget, !autoAvailable);
    setWidgetDisabled(durationWidget, autoEnabled);
    node.graph?.setDirtyCanvas?.(true, true);
    return { autoAvailable, autoEnabled };
}

function graphLink(graph, linkId) {
    return graph?._links?.get?.(linkId) ?? graph?.links?.[linkId] ?? null;
}

function transferInputLink(node, fromIndex, toIndex) {
    const from = node.inputs?.[fromIndex];
    const to = node.inputs?.[toIndex];
    if (!from || !to || from.link == null || to.link != null) return false;
    const linkId = from.link;
    const link = graphLink(node.graph, linkId);
    to.link = linkId;
    if (link) link.target_slot = toIndex;
    // removeInput() disconnects the link stored on the removed slot. Clear it
    // only after the destination and graph link have been updated.
    from.link = null;
    return true;
}

function canonicalInputName(name) {
    return String(name || "").split(".").pop();
}

function normalizeOutputs(node) {
    let changed = false;
    const desired = new Map([
        ["positive", "CONDITIONING"],
        ["av_latent", "LATENT"],
        ["audio", "AUDIO"],
    ]);

    // v18 and earlier exposed a MODEL passthrough followed by diagnostics.
    // Remove those sockets first so LiteGraph shifts the existing positive /
    // latent / audio links to their new slots instead of relabelling a MODEL
    // socket as CONDITIONING.
    for (let index = (node.outputs?.length || 0) - 1; index >= 0; index -= 1) {
        const output = node.outputs[index];
        const name = canonicalInputName(output?.name);
        if (name === "model" || String(output?.type || "").toUpperCase() === "MODEL" || !desired.has(name)) {
            node.removeOutput?.(index);
            changed = true;
        }
    }

    const ensure = (index, name, type) => {
        const current = node.outputs?.[index];
        if (!current) {
            const created = node.addOutput?.(name, type);
            if (created) {
                created.label = name;
                created.localized_name = name;
            }
            changed = true;
            return;
        }
        if (canonicalInputName(current.name) !== name || String(current.type || "") !== type) {
            // Unexpected old ordering: remove only this incompatible socket and
            // recreate it. Normal migrations retain links because removeOutput(0)
            // above shifts the official outputs into the expected positions.
            node.removeOutput?.(index);
            const created = node.addOutput?.(name, type);
            if (created) {
                created.label = name;
                created.localized_name = name;
            }
            changed = true;
            return;
        }
        current.name = name;
        current.label = name;
        current.localized_name = name;
    };

    ensure(0, "positive", "CONDITIONING");
    ensure(1, "av_latent", "LATENT");
    ensure(2, "audio", "AUDIO");
    while ((node.outputs?.length || 0) > 3) {
        node.removeOutput?.(node.outputs.length - 1);
        changed = true;
    }
    if (changed) node.graph?.setDirtyCanvas?.(true, true);
    return changed;
}

function externalInputName(name) {
    const match = String(name || "").match(/^(ref_video_audio|ref_image|ref_video|ref_audio)_(\d+)$/);
    return match ? `${match[1]}_${Number(match[2]) - 1}` : String(name || "");
}

function inputByName(node, name) {
    const target = externalInputName(name);
    return node.inputs?.find((input) => canonicalInputName(input.name) === target) || null;
}

function linked(node, name) {
    return inputByName(node, name)?.link != null;
}

function graphNodeById(graph, nodeId) {
    if (nodeId == null) return null;
    const direct = graph?.getNodeById?.(nodeId);
    if (direct) return direct;
    const store = graph?._nodes_by_id;
    const mapped = store?.get?.(nodeId) ?? store?.[nodeId];
    if (mapped) return mapped;
    return graph?._nodes?.find?.((candidate) => String(candidate?.id) === String(nodeId)) || null;
}

function stringWidgetValue(item) {
    return typeof item?.value === "string" ? item.value : null;
}

function promptSource(node) {
    const localWidget = widget(node, "prompt");
    const input = inputByName(node, "prompt");
    if (!input || input.link == null) {
        return { connected: false, readable: true, value: String(localWidget?.value || ""), widget: localWidget || null };
    }

    const link = graphLink(node.graph, input.link);
    if (!link) return { connected: true, readable: false, value: "", widget: null };
    const originId = link.origin_id ?? link.originId;
    const originSlot = Number(link.origin_slot ?? link.originSlot ?? 0);
    const origin = graphNodeById(node.graph, originId);
    if (!origin) return { connected: true, readable: false, value: "", widget: null };

    const output = origin.outputs?.[originSlot];
    const preferredNames = [
        output?.widget?.name,
        output?.name,
        output?.label,
        "text",
        "string",
        "value",
        "prompt",
    ].filter(Boolean).map(canonicalInputName);
    for (const name of preferredNames) {
        const sourceWidget = origin.widgets?.find((candidate) => canonicalInputName(candidate?.name) === name);
        const value = stringWidgetValue(sourceWidget);
        if (value != null) return { connected: true, readable: true, value, widget: sourceWidget };
    }

    const outputValue = origin.getOutputData?.(originSlot);
    if (typeof outputValue === "string") {
        return { connected: true, readable: true, value: outputValue, widget: null };
    }
    for (const key of ["text", "string", "value", "prompt"]) {
        if (typeof origin.properties?.[key] === "string") {
            return { connected: true, readable: true, value: origin.properties[key], widget: null };
        }
    }
    const stringWidgets = (origin.widgets || []).filter((candidate) => stringWidgetValue(candidate) != null);
    if (stringWidgets.length === 1) {
        return { connected: true, readable: true, value: stringWidgets[0].value, widget: stringWidgets[0] };
    }
    const serializedCandidates = [origin.widgets_values];
    for (const values of serializedCandidates) {
        const strings = Array.isArray(values) ? values.filter((value) => typeof value === "string") : [];
        if (strings.length === 1) return { connected: true, readable: true, value: strings[0], widget: null };
    }
    return { connected: true, readable: false, value: "", widget: null };
}

const WIDGET_CHANGE_HOOKS = new WeakMap();

function subscribeWidgetChanges(sourceWidget, listener) {
    if (!sourceWidget || typeof listener !== "function") return () => {};
    let hook = WIDGET_CHANGE_HOOKS.get(sourceWidget);
    if (!hook) {
        const original = sourceWidget.callback;
        hook = { original, listeners: new Set(), wrapper: null };
        hook.wrapper = function () {
            const result = hook.original?.apply(this, arguments);
            for (const callback of [...hook.listeners]) callback();
            return result;
        };
        sourceWidget.callback = hook.wrapper;
        WIDGET_CHANGE_HOOKS.set(sourceWidget, hook);
    }
    hook.listeners.add(listener);

    const domTargets = [sourceWidget.inputEl, sourceWidget.element, sourceWidget.domElement, sourceWidget.el]
        .filter((candidate, index, all) => candidate?.addEventListener && all.indexOf(candidate) === index);
    for (const target of domTargets) target.addEventListener("input", listener);

    return () => {
        for (const target of domTargets) target.removeEventListener("input", listener);
        const current = WIDGET_CHANGE_HOOKS.get(sourceWidget);
        current?.listeners.delete(listener);
        if (current && !current.listeners.size) {
            if (sourceWidget.callback === current.wrapper) sourceWidget.callback = current.original;
            WIDGET_CHANGE_HOOKS.delete(sourceWidget);
        }
    };
}

function subscribePromptSource(node, listener) {
    const source = promptSource(node);
    return source.connected && source.widget ? subscribeWidgetChanges(source.widget, listener) : () => {};
}

const INPUT_LABEL_RESTORE = new WeakMap();
const STATE_COMMIT_FRAMES = new WeakMap();

function restoreOriginalInputLabels(node) {
    const restorable = /^(?:clip|vae|audio_vae|first_frame|last_frame|ref_image_\d+|ref_video_\d+|ref_video_audio_\d+|ref_audio_\d+)$/;
    let changed = false;
    node.inputs?.forEach((input) => {
        const label = canonicalInputName(input.name);
        if (!restorable.test(label)) return;
        if (input.label !== label) {
            input.label = label;
            changed = true;
        }
        if (input.localized_name !== label) {
            input.localized_name = label;
            changed = true;
        }
        if (input.widget && input.widget.label !== label) {
            input.widget.label = label;
            changed = true;
        }
    });
    if (changed) node.graph?.setDirtyCanvas?.(true, true);
    return changed;
}

function scheduleOriginalInputLabels(node) {
    restoreOriginalInputLabels(node);
    const oldFrame = INPUT_LABEL_RESTORE.get(node);
    if (oldFrame) cancelAnimationFrame(oldFrame);
    let remaining = 2;
    const apply = () => {
        restoreOriginalInputLabels(node);
        remaining -= 1;
        if (remaining > 0) INPUT_LABEL_RESTORE.set(node, requestAnimationFrame(apply));
        else INPUT_LABEL_RESTORE.delete(node);
    };
    INPUT_LABEL_RESTORE.set(node, requestAnimationFrame(apply));
}

function removeLegacyModelInputs(node) {
    const remove = [];
    node.inputs?.forEach((input, index) => {
        const name = canonicalInputName(input?.name);
        if (name === "model" || name === "fl2va_model" || name === "ref2va_model") remove.push(index);
    });
    remove.sort((a,b)=>b-a).forEach((index)=> node.removeInput?.(index));
    if (remove.length) node.graph?.setDirtyCanvas?.(true, true);
    return Boolean(remove.length);
}

function migrateDurationInput(info) {
    if (!Array.isArray(info?.inputs)) return false;
    let changed = false;
    for (const input of info.inputs) {
        if (canonicalInputName(input?.name) !== "length") continue;
        const rawName = String(input.name);
        const prefix = rawName.includes(".")
            ? rawName.slice(0, rawName.lastIndexOf(".") + 1)
            : "";
        input.name = `${prefix}duration`;
        if (input.localized_name === "length") input.localized_name = "duration";
        if (input.label === "length") input.label = "duration";
        if (input.widget?.name === "length") input.widget.name = "duration";
        if (input.widget?.label === "length") input.widget.label = "duration";
        changed = true;
    }
    return changed;
}

function migrateWidgets(info, savedVersion = 0) {
    let values = info?.widgets_values;
    if (!Array.isArray(values)) return;
    values = [...values];

    const mode = String(values[0] || "text_to_video");
    const version = Number(savedVersion || 0);

    // v16 temporarily made ref_image_size a persistent widget in every mode.
    // v17 restores mode-specific widgets, so non-reference workflows must drop
    // that extra value while omni_reference keeps it at index 1.
    if (version === 16) {
        if (mode !== "omni_reference" && ["match", "max"].includes(values[1])) {
            values.splice(1, 1);
        }
    } else if (["match", "max"].includes(values[5])) {
        // Older releases stored ref_image_size after duration.
        values = mode === "omni_reference"
            ? [values[0], values[5], values[1], values[2], values[3], values[4], values[6]]
            : [values[0], values[1], values[2], values[3], values[4], values[6]];
    }

    if (typeof values[values.length - 1] === "string" && typeof values[values.length - 2] !== "boolean") {
        values.splice(values.length - 1, 0, false);
    }

    // v11 and earlier stored frame counts. Integer seconds are valid from v15.
    const durationIndex = values.length - 3;
    const legacyValue = Number(values[durationIndex]);
    if (
        version < 15
        && Number.isInteger(legacyValue)
        && legacyValue >= MIN_LEGACY_FRAME_VALUE
        && legacyValue <= LEGACY_MAX_FRAME_VALUE
    ) {
        values[durationIndex] = Number((legacyValue / H3_FPS).toFixed(3));
    }
    info.widgets_values = values;
}

function expandCollapsedAutogrowInputs(node) {
    const groups = {
        ref_images: ["ref_image_0", "IMAGE"],
        ref_videos: ["ref_video_0", "IMAGE"],
        ref_video_audios: ["ref_video_audio_0", "AUDIO"],
        ref_audios: ["ref_audio_0", "AUDIO"],
    };
    let changed = false;
    node.inputs?.forEach((input) => {
        const target = groups[canonicalInputName(input?.name)];
        if (!target) return;
        const [child, type] = target;
        input.name = `${input.name}.${child}`;
        input.type = type;
        input.label = child;
        input.localized_name = child;
        changed = true;
    });
    if (changed) node.graph?.setDirtyCanvas?.(true, true);
    return changed;
}

function ensureNextReferenceInputs(node) {
    if (widget(node, "mode")?.value !== "omni_reference" || typeof node.addInput !== "function") return false;
    const groups = [["ref_image_", 9, "IMAGE"], ["ref_video_", 3, "IMAGE"], ["ref_video_audio_", 3, "AUDIO"], ["ref_audio_", 3, "AUDIO"]];
    let changed = false;
    for (const [prefix, count, type] of groups) {
        const inputs = Array.from({ length: count }, (_, index) =>
            node.inputs?.find((input) => canonicalInputName(input?.name) === `${prefix}${index}`)
        );
        const lastConnected = inputs.reduce((last, input, index) => input?.link != null ? index : last, -1);
        const next = lastConnected + 1;
        if (lastConnected < 0 || next >= count || inputs[next]) continue;
        const previous = inputs[lastConnected];
        const rawName = String(previous.name || "");
        const groupPath = rawName.includes(".") ? rawName.slice(0, rawName.lastIndexOf(".") + 1) : "";
        const name = `${groupPath}${prefix}${next}`;
        const input = node.addInput(name, type, { shape: previous.shape });
        input.label = `${prefix}${next}`;
        input.localized_name = `${prefix}${next}`;
        changed = true;
    }
    if (changed) node.graph?.setDirtyCanvas?.(true, true);
    return changed;
}

function pruneModeInputs(node) {
    const mode = widget(node, "mode")?.value;
    const modeInput = /^(?:first_frame|last_frame|ref_image_\d+|ref_video_\d+|ref_video_audio_\d+|ref_audio_\d+)$/;
    const allowed = (name) => mode === "first_last_frame"
        ? name === "first_frame" || name === "last_frame"
        : mode === "omni_reference" && /^(?:audio_vae|ref_image_\d+|ref_video_\d+|ref_video_audio_\d+|ref_audio_\d+)$/.test(name);
    const kept = new Map();
    const remove = [];
    node.inputs?.forEach((input, index) => {
        const name = canonicalInputName(input.name);
        if (!modeInput.test(name)) return;
        if (!allowed(name) || kept.has(name)) {
            const target = kept.get(name);
            if (target != null) transferInputLink(node, index, target);
            remove.push(index);
        } else {
            kept.set(name, index);
        }
    });
    remove.reverse().forEach((index) => node.removeInput(index));
    restoreOriginalInputLabels(node);
}

function viewUrl(path) {
    const parts = path.split("/");
    const filename = parts.pop();
    return api.apiURL(`/view?filename=${encodeURIComponent(filename)}&subfolder=${encodeURIComponent(parts.join("/"))}&type=input`);
}

function element(tag, properties = {}, children = []) {
    const item = document.createElement(tag);
    Object.assign(item, properties);
    item.append(...children);
    return item;
}

const SVG_NS = "http://www.w3.org/2000/svg";
const ICON_DEFS = {
    trim: {
        size: 12,
        paths: [
            ["circle", { cx: "6", cy: "6", r: "3" }],
            ["circle", { cx: "6", cy: "18", r: "3" }],
            ["line", { x1: "20", y1: "4", x2: "8.12", y2: "15.88" }],
            ["line", { x1: "14.47", y1: "14.48", x2: "20", y2: "20" }],
            ["line", { x1: "8.12", y1: "8.12", x2: "12", y2: "12" }],
        ],
    },
    replace: {
        size: 12,
        paths: [
            ["path", { d: "M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" }],
            ["path", { d: "M3 3v5h5" }],
            ["path", { d: "M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16" }],
            ["path", { d: "M16 16h5v5" }],
        ],
    },
    close: {
        size: 12,
        strokeWidth: "2.2",
        paths: [
            ["line", { x1: "18", y1: "6", x2: "6", y2: "18" }],
            ["line", { x1: "6", y1: "6", x2: "18", y2: "18" }],
        ],
    },
    play: {
        size: 11,
        fill: "currentColor",
        stroke: "none",
        paths: [["polygon", { points: "6 4 20 12 6 20 6 4" }]],
    },
    pause: {
        size: 11,
        fill: "currentColor",
        stroke: "none",
        paths: [
            ["rect", { x: "6", y: "4", width: "4", height: "16", rx: "1" }],
            ["rect", { x: "14", y: "4", width: "4", height: "16", rx: "1" }],
        ],
    },
    plug: {
        size: 14,
        paths: [
            ["path", { d: "M12 22v-5" }],
            ["path", { d: "M9 8V2" }],
            ["path", { d: "M15 8V2" }],
            ["path", { d: "M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z" }],
        ],
    },
};

function svgIcon(name) {
    const def = ICON_DEFS[name];
    if (!def) return document.createTextNode("");
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("width", String(def.size));
    svg.setAttribute("height", String(def.size));
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", def.fill || "none");
    svg.setAttribute("stroke", def.stroke || "currentColor");
    svg.setAttribute("stroke-width", def.strokeWidth || "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    for (const [tag, attrs] of def.paths) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
        svg.append(node);
    }
    return svg;
}

function iconButton(iconName, title, onClick, className = "") {
    return element("button", {
        type: "button",
        title,
        ariaLabel: title,
        className: `h3u-icon-btn${className ? ` ${className}` : ""}`,
        onclick: (event) => {
            event.stopPropagation();
            onClick(event);
        },
    }, [svgIcon(iconName)]);
}

function ghostButton(label, onClick, active = false) {
    return element("button", {
        type: "button",
        textContent: label,
        className: `h3u-ghost-btn${active ? " active" : ""}`,
        onclick: (event) => {
            event.stopPropagation();
            onClick(event);
        },
    });
}

function statPill(text, variant, title = "") {
    const props = { className: `h3u-pill h3u-pill-${variant}`, textContent: text };
    if (title) props.title = title;
    return element("span", props);
}

function sectionHeader(title, dotColor, hint = "") {
    return element("div", { className: "h3u-sec-head" }, [
        element("div", { className: "h3u-sec-title" }, [
            element("span", { className: "h3u-dot", style: `background:${dotColor}` }),
            document.createTextNode(title),
        ]),
        hint ? element("span", { className: "h3u-sec-hint", textContent: hint }) : null,
    ].filter(Boolean));
}

function hideWidget(widget) {
    // Modern ComfyUI lays DOM/Vue widgets out through `hidden`; old LiteGraph
    // builds only honor computeSize/draw. Apply both paths while leaving the
    // widget serializable so media_state is still saved in the workflow.
    widget.hidden = true;
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    for (const candidate of [widget.element, widget.inputEl, widget.domElement, widget.el]) {
        if (!(candidate instanceof HTMLElement)) continue;
        candidate.style.setProperty("display", "none", "important");
        candidate.style.setProperty("height", "0", "important");
        candidate.style.setProperty("min-height", "0", "important");
        const host = candidate.closest(".dom-widget");
        host?.style.setProperty("display", "none", "important");
        host?.style.setProperty("height", "0", "important");
        host?.style.setProperty("min-height", "0", "important");
    }
}

function setState(node, stateWidget, state) {
    const serialized = JSON.stringify(state);
    if (stateWidget.value === serialized) return;
    stateWidget.value = serialized;
    const pending = STATE_COMMIT_FRAMES.get(node);
    if (pending) cancelAnimationFrame(pending);
    STATE_COMMIT_FRAMES.set(node, requestAnimationFrame(() => {
        STATE_COMMIT_FRAMES.delete(node);
        stateWidget.callback?.(stateWidget.value);
        node.graph?.setDirtyCanvas?.(true, true);
    }));
}

async function upload(accept) {
    const input = element("input", { type: "file", accept });
    const file = await new Promise((resolve) => {
        let settled = false;
        const finish = (value) => {
            if (settled) return;
            settled = true;
            resolve(value);
        };
        input.onchange = () => finish(input.files?.[0]);
        input.oncancel = () => finish(null);
        input.click();
    });
    return file ? uploadFile(file) : null;
}

async function readJsonResponse(response, label) {
    const text = await response.text();
    let result;
    try { result = JSON.parse(text); } catch { result = null; }
    if (!response.ok) {
        if (result?.error) throw new Error(result.error);
        throw new Error(`${label}失败 (${response.status})，服务端响应异常，请重启 ComfyUI 后重试`);
    }
    if (!result || Array.isArray(result) || typeof result !== "object") {
        throw new Error(`${label}服务端响应异常 (${response.status})，请重启 ComfyUI 后重试`);
    }
    return result;
}

async function uploadFile(file) {
    const kind = fileKind(file);
    if (!kind) throw new Error("不支持的媒体文件格式");
    if (file.size > MAX_UPLOAD_BYTES) throw new Error("文件超过 512 MiB 上限");
    const data = new FormData();
    data.append("image", file);
    data.append("type", "input");
    data.append("subfolder", MEDIA_SUBDIR);
    const uploadResponse = await api.fetchApi("/upload/image", { method: "POST", body: data });
    if (uploadResponse.status === 413) {
        throw new Error("上传失败 (413)，ComfyUI 的 --max-upload-size 或代理上传上限可能低于插件的 512 MiB，请缩小文件或检查上传限制");
    }
    const uploaded = await readJsonResponse(uploadResponse, "上传");
    if (typeof uploaded.name !== "string" || !uploaded.name) {
        throw new Error("上传服务未返回文件名，请重启 ComfyUI 后重试");
    }
    const path = [uploaded.subfolder, uploaded.name].filter(Boolean).join("/");
    const inspectResponse = await api.fetchApi("/minimax_h3_unified/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path, kind, mime: file.type }),
    });
    if (!inspectResponse.ok) {
        if (inspectResponse.status === 404 || inspectResponse.status === 405) {
            throw new Error("插件后端仍是旧版本，请完全重启 ComfyUI 后再刷新浏览器");
        }
    }
    const result = await readJsonResponse(inspectResponse, "媒体检查");
    return { ...result, name: file.name };
}

function bindSlotDrop(zone, kind, choose) {
    zone.tabIndex = 0;
    zone.setAttribute("role", "button");
    zone.onkeydown = (event) => {
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            choose();
        }
    };
    zone.onpointerdown = (event) => event.stopPropagation();
    zone.ondragenter = zone.ondragover = (event) => {
        event.preventDefault();
        event.stopPropagation();
        zone.classList.add("h3u-drop-active");
    };
    zone.ondragleave = () => zone.classList.remove("h3u-drop-active");
    zone.ondrop = (event) => {
        event.preventDefault();
        event.stopPropagation();
        zone.classList.remove("h3u-drop-active");
        const file = event.dataTransfer?.files?.[0];
        if (file) choose(file);
    };
    return zone;
}

async function uploadToSlot(node, stateWidget, state, slot, kind, file, rerender) {
    const pending = PENDING_UPLOADS.get(state);
    if (!pending) return;
    if (pending.has(slot)) throw new Error("该槽位正在上传，请稍后重试");
    const previous = state[slot];
    const accept = kind === "image" ? ".png,.jpg,.jpeg,.webp" : kind === "video" ? ".mp4,.webm,.mov,.mkv" : ".wav,.mp3,.flac,.ogg,.m4a,.aac";
    pending.add(slot);
    try {
        const uploaded = file ? await uploadFile(file) : await upload(accept);
        if (!uploaded || !PENDING_UPLOADS.has(state)) return;
        if (linked(node, slot) || state[slot] !== previous) {
            throw new Error("槽位已变更，未使用本次上传的文件");
        }
        if (uploaded.kind !== kind) {
            throw new Error(`该槽位需要${kind === "image" ? "图片" : kind === "video" ? "视频" : "音频"}，实际上传的是${uploaded.kind || "未知媒体"}`);
        }
        state[slot] = { ...uploaded, trim_start: 0, trim_end: uploaded.duration || 0, use_audio: false };
        setState(node, stateWidget, state);
        rerender();
    } finally {
        pending.delete(slot);
    }
}

function makeSlotChooser(node, stateWidget, state, slot, kind, rerender) {
    return async (file = null) => {
        try {
            if (file) {
                const detected = fileKind(file);
                if (detected && detected !== kind) {
                    throw new Error(`该槽位需要${kind === "image" ? "图片" : kind === "video" ? "视频" : "音频"}，拖入的文件扩展名属于${detected === "image" ? "图片" : detected === "video" ? "视频" : "音频"}`);
                }
            }
            await uploadToSlot(node, stateWidget, state, slot, kind, file, rerender);
        } catch (error) {
            alert(error.message);
        }
    };
}

function buildRulerTicks(duration) {
    const steps = 6;
    const ticks = [];
    for (let index = 0; index <= steps; index += 1) {
        const pct = (index / steps) * 100;
        const seconds = (duration * index) / steps;
        const edgeClass = index === 0 ? " first" : index === steps ? " last" : "";
        ticks.push(element("span", {
            className: `h3u-ruler-tick${edgeClass}`,
            style: `left:${pct}%`,
            textContent: `${seconds.toFixed(1)}s`,
        }));
    }
    return ticks;
}

function trimControls(node, stateWidget, state, slot, item, media, kind, url, options = {}) {
    const { title = kind === "video" ? "视频轨道裁剪" : "音频轨道波形裁剪", onClose = null, cardRangeEl = null, rerender = null } = options;
    const rawDuration = Number(item.duration || 0);
    const duration = Number.isFinite(rawDuration) ? Math.max(0, rawDuration) : 0;
    const rawStart = Number(item.trim_start || 0);
    const rawEnd = Number(item.trim_end || duration);
    let trimStart = Number.isFinite(rawStart) ? Math.min(duration, Math.max(0, rawStart)) : 0;
    let trimEnd = Number.isFinite(rawEnd) ? Math.min(duration, Math.max(trimStart, rawEnd)) : duration;

    const themeClass = kind === "paired" ? " pair-theme" : kind === "audio" ? " aud-theme" : "";
    const pillVariant = kind === "paired" ? "pair" : kind === "audio" ? "aud" : "vid";
    const controls = element("div", { className: `h3u-trimmer-drawer${themeClass}` });
    controls.onpointerdown = controls.onmousedown = controls.ontouchstart = (event) => event.stopPropagation();

    const durationPill = statPill("", pillVariant);
    const headRight = element("div", { className: "h3u-trimmer-head-right" }, [
        durationPill,
        onClose ? ghostButton("收起", onClose) : null,
    ].filter(Boolean));

    const header = element("div", { className: "h3u-trimmer-head" }, [
        element("div", { className: "h3u-trimmer-title-group" }, [
            element("span", { className: "h3u-trimmer-icon-badge" }, [svgIcon("trim")]),
            element("strong", { textContent: title }),
            element("span", { className: "h3u-trimmer-filename", textContent: item.name || "" }),
        ]),
        headRight,
    ]);

    const timeline = element("div", { className: "h3u-track-lane" });
    const trackBg = element("div", { className: "h3u-track-bg" });
    const maskLeft = element("div", { className: "h3u-mask h3u-mask-left" });
    const maskRight = element("div", { className: "h3u-mask h3u-mask-right" });

    if (kind !== "video") {
        const canvas = element("canvas", { width: 1000, height: 52, className: "h3u-track-wave" });
        canvas.onpointerdown = (event) => event.stopPropagation();
        trackBg.append(canvas);
        const loadWaveform = setupWaveformPreview(canvas, url, item);
        if (loadWaveform) headRight.prepend(loadWaveform);
    } else {
        const cells = Array.from({ length: 12 }, () => element("div", { className: "h3u-filmstrip-cell" }));
        trackBg.append(
            element("div", { className: "h3u-filmstrip-cells" }, cells),
            element("div", { className: "h3u-track-watermark", textContent: "24 FPS · 拖动左右手柄或框体调整区间" }),
        );
    }
    trackBg.append(maskLeft, maskRight);

    const tipStart = element("span", { className: "h3u-handle-tip" });
    const tipEnd = element("span", { className: "h3u-handle-tip" });
    const handleLeft = element("div", { className: "h3u-trim-handle h3u-trim-handle-left" }, [tipStart]);
    const handleRight = element("div", { className: "h3u-trim-handle h3u-trim-handle-right" }, [tipEnd]);
    const trimWindow = element("div", { className: "h3u-trim-window" }, [handleLeft, handleRight]);
    const playhead = element("div", { className: "h3u-playhead" });
    timeline.append(trackBg, trimWindow, playhead);

    const stage = element("div", { className: "h3u-timeline-stage" }, [
        element("div", { className: "h3u-ruler" }, buildRulerTicks(duration)),
        element("div", { className: "h3u-track-lane-wrap" }, [timeline]),
    ]);

    const startNumber = element("input", { type: "number", min: 0, max: duration, step: 0.001, value: trimStart.toFixed(3), className: "h3u-num-input" });
    const endNumber = element("input", { type: "number", min: 0, max: duration, step: 0.001, value: trimEnd.toFixed(3), className: "h3u-num-input" });

    const syncTrack = () => {
        const leftPct = duration > 0 ? (trimStart / duration) * 100 : 0;
        const rightPct = duration > 0 ? (trimEnd / duration) * 100 : 100;
        trimWindow.style.left = `${leftPct}%`;
        trimWindow.style.width = `${Math.max(0, rightPct - leftPct)}%`;
        maskLeft.style.width = `${leftPct}%`;
        maskRight.style.width = `${Math.max(0, 100 - rightPct)}%`;
        tipStart.textContent = `${trimStart.toFixed(2)}s`;
        tipEnd.textContent = `${trimEnd.toFixed(2)}s`;
        durationPill.textContent = `选区 ${(trimEnd - trimStart).toFixed(2)}s / ${duration.toFixed(2)}s`;
        if (document.activeElement !== startNumber) startNumber.value = trimStart.toFixed(3);
        if (document.activeElement !== endNumber) endNumber.value = trimEnd.toFixed(3);
        if (cardRangeEl) cardRangeEl.textContent = `${trimStart.toFixed(1)}–${trimEnd.toFixed(1)}s`;
    };

    const commit = () => {
        item.trim_start = trimStart;
        item.trim_end = trimEnd;
        syncTrack();
        setState(node, stateWidget, state);
    };

    const minGap = duration > 0 ? Math.min(0.05, duration * 0.05) : 0;
    const startDrag = (event, mode, activeHandle = null) => {
        if (event.button != null && event.button !== 0) return;
        event.preventDefault();
        event.stopPropagation();
        if (duration <= 0) return;
        const bounds = timeline.getBoundingClientRect();
        const initX = event.clientX;
        const initStart = trimStart;
        const initEnd = trimEnd;
        const span = initEnd - initStart;
        activeHandle?.classList.add("dragging");
        timeline.setPointerCapture?.(event.pointerId);

        const timeAt = (clientX) => duration * Math.min(1, Math.max(0, (clientX - bounds.left) / Math.max(1, bounds.width)));
        const onMove = (pointer) => {
            pointer.stopPropagation();
            if (mode === "start") {
                trimStart = Math.min(initEnd - minGap, Math.max(0, timeAt(pointer.clientX)));
            } else if (mode === "end") {
                trimEnd = Math.max(initStart + minGap, Math.min(duration, timeAt(pointer.clientX)));
            } else if (mode === "move") {
                const dt = ((pointer.clientX - initX) / Math.max(1, bounds.width)) * duration;
                const clamped = Math.max(0, Math.min(duration - span, initStart + dt));
                trimStart = clamped;
                trimEnd = clamped + span;
            }
            commit();
        };
        const onStop = (pointer) => {
            pointer.stopPropagation();
            activeHandle?.classList.remove("dragging");
            timeline.removeEventListener("pointermove", onMove);
            timeline.removeEventListener("pointerup", onStop);
            timeline.removeEventListener("pointercancel", onStop);
        };
        timeline.addEventListener("pointermove", onMove);
        timeline.addEventListener("pointerup", onStop);
        timeline.addEventListener("pointercancel", onStop);
    };

    handleLeft.onpointerdown = (event) => startDrag(event, "start", handleLeft);
    handleRight.onpointerdown = (event) => startDrag(event, "end", handleRight);
    trimWindow.onpointerdown = (event) => {
        if (event.target.closest(".h3u-trim-handle")) return;
        startDrag(event, "move", null);
    };
    timeline.onpointerdown = (event) => {
        if (event.button != null && event.button !== 0) return;
        if (event.target.closest(".h3u-trim-window") || duration <= 0) return;
        const bounds = timeline.getBoundingClientRect();
        const t = duration * Math.min(1, Math.max(0, (event.clientX - bounds.left) / Math.max(1, bounds.width)));
        const mode = Math.abs(t - trimStart) <= Math.abs(t - trimEnd) ? "start" : "end";
        if (mode === "start") trimStart = Math.min(trimEnd - minGap, Math.max(0, t));
        else trimEnd = Math.max(trimStart + minGap, Math.min(duration, t));
        commit();
        startDrag(event, mode, mode === "start" ? handleLeft : handleRight);
    };

    startNumber.onchange = () => {
        const value = Math.min(duration, Math.max(0, Number(startNumber.value) || 0));
        trimStart = Math.min(value, Math.max(0, trimEnd - 0.001));
        commit();
    };
    endNumber.onchange = () => {
        const value = Math.min(duration, Math.max(0, Number(endNumber.value) || 0));
        trimEnd = Math.max(value, Math.min(duration, trimStart + 0.001));
        commit();
    };

    const inputsGroup = element("div", { className: "h3u-trimmer-inputs" }, [
        element("label", {}, [document.createTextNode("入点"), startNumber, document.createTextNode("s")]),
        element("label", {}, [document.createTextNode("出点"), endNumber, document.createTextNode("s")]),
    ]);

    if (kind === "video") {
        const audioAvailability = videoAudioAvailability(item);
        if (audioAvailability === "absent") {
            item.use_audio = false;
            inputsGroup.append(element("span", { className: "h3u-note", textContent: "(该视频不含音轨)" }));
        } else {
            const useAudio = element("input", { type: "checkbox", checked: Boolean(item.use_audio) });
            useAudio.onchange = () => {
                item.use_audio = useAudio.checked;
                setState(node, stateWidget, state);
                rerender?.();
            };
            const suffix = audioAvailability === "unknown" ? "（运行时确认）" : "";
            inputsGroup.append(element("label", { className: "h3u-check" }, [
                useAudio,
                document.createTextNode(`使用视频原声${suffix}`),
            ]));
        }
    }

    const actionsGroup = element("div", { className: "h3u-trimmer-actions" });
    if (media instanceof HTMLMediaElement) {
        const playBtn = element("button", {
            type: "button",
            className: "h3u-ghost-btn",
            onclick: () => {
                media.currentTime = trimStart;
                media.play();
            },
        }, [svgIcon("play"), document.createTextNode("播放选区")]);
        const pauseBtn = element("button", {
            type: "button",
            className: "h3u-ghost-btn",
            onclick: () => media.pause(),
        }, [svgIcon("pause"), document.createTextNode("暂停")]);
        media.ontimeupdate = () => {
            if (duration > 0) {
                playhead.style.left = `${Math.min(100, Math.max(0, (media.currentTime / duration) * 100))}%`;
                playhead.classList.toggle("active", !media.paused || media.currentTime > 0);
            }
            if (media.currentTime >= trimEnd) media.pause();
        };
        media.onpause = media.onended = () => {
            if (media.currentTime <= trimStart || media.currentTime >= trimEnd) playhead.classList.remove("active");
        };
        actionsGroup.append(playBtn, pauseBtn);
    }
    actionsGroup.append(ghostButton("重置", () => {
        trimStart = 0;
        trimEnd = duration;
        commit();
    }));

    controls.append(
        header,
        media ? element("div", { className: "h3u-trimmer-media" }, [media]) : null,
        stage,
        element("div", { className: "h3u-trimmer-controls" }, [inputsGroup, actionsGroup]),
    );
    controls.replaceChildren(...[...controls.childNodes].filter(Boolean));
    syncTrack();
    return controls;
}

function paintWaveformMessage(canvas, text) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#8794a8";
    ctx.fillText(text, canvas.width / 2, canvas.height / 2);
}

function paintWaveform(canvas, peaks) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#72a7ff";
    ctx.beginPath();
    for (let x = 0; x < peaks.length; x++) {
        const peak = peaks[x];
        ctx.moveTo(x, canvas.height / 2 - peak * canvas.height / 2);
        ctx.lineTo(x, canvas.height / 2 + peak * canvas.height / 2);
    }
    ctx.stroke();
}

async function waveformPeaks(url, width) {
    const key = `${url}|${width}`;
    const cached = WAVEFORM_CACHE.get(key);
    const response = await fetch(url, {
        cache: "no-store",
        headers: cached ? { "If-None-Match": cached.etag } : {},
    });
    if (cached && response.status === 304) return cached.promise;
    if (!response.ok) throw new Error(`波形文件读取失败 (${response.status})`);
    if (Number(response.headers.get("Content-Length")) > MAX_WAVEFORM_BYTES) {
        await response.body?.cancel();
        throw new Error("文件超过波形预览上限");
    }
    const etag = response.headers.get("ETag");
    const promise = (async () => {
        const bytes = await response.arrayBuffer();
        const AudioContextClass = globalThis.AudioContext || globalThis.webkitAudioContext;
        if (!AudioContextClass) throw new Error("浏览器不支持 AudioContext");
        const context = new AudioContextClass();
        try {
            const audio = await context.decodeAudioData(bytes);
            const data = audio.getChannelData(0);
            const peaks = new Float32Array(width);
            const step = Math.max(1, Math.ceil(data.length / width));
            for (let x = 0; x < width; x++) {
                let peak = 0;
                const end = Math.min(data.length, (x + 1) * step);
                for (let i = x * step; i < end; i++) peak = Math.max(peak, Math.abs(data[i]));
                peaks[x] = peak;
            }
            return peaks;
        } finally {
            await context.close().catch(() => {});
        }
    })();
    if (!etag) {
        WAVEFORM_CACHE.delete(key);
        return promise;
    }
    WAVEFORM_CACHE.set(key, { etag, promise });
    if (WAVEFORM_CACHE.size > MAX_WAVEFORM_CACHE_ITEMS) {
        WAVEFORM_CACHE.delete(WAVEFORM_CACHE.keys().next().value);
    }
    try {
        return await promise;
    } catch (error) {
        if (WAVEFORM_CACHE.get(key)?.promise === promise) WAVEFORM_CACHE.delete(key);
        throw error;
    }
}

function setupWaveformPreview(canvas, url, item) {
    const fileBytes = Number(item?.size || 0);
    const duration = Number(item?.duration || 0);
    if ((fileBytes > 0 && fileBytes > MAX_WAVEFORM_BYTES) || (duration > 0 && duration > MAX_WAVEFORM_SECONDS)) {
        paintWaveformMessage(canvas, "文件较长，已禁用整段波形解码");
        canvas.title = "可使用上方播放器定位；为避免占用大量内存，不在浏览器中解码整段波形";
        return;
    }
    paintWaveformMessage(canvas, "使用上方「加载波形」按钮查看波形");
    const button = ghostButton("加载波形", async () => {
        button.disabled = true;
        button.textContent = "加载中…";
        paintWaveformMessage(canvas, "正在加载波形…");
        try {
            const peaks = await waveformPeaks(url, canvas.width);
            if (canvas.isConnected) paintWaveform(canvas, peaks);
            button.remove();
        } catch {
            if (canvas.isConnected) paintWaveformMessage(canvas, "无法解析波形");
            button.textContent = "重试波形";
            button.disabled = false;
        }
    });
    return button;
}

function slotTagMap(node, state) {
    const tags = new Map();
    for (const item of referenceItems(node, state)) {
        const label = promptMentionLabel(item);
        if (item.slot.startsWith("ref_video_") && !item.slot.startsWith("ref_video_audio_") && item.kind === "audio") {
            tags.set(`${item.slot}:orig_audio`, label);
        } else {
            tags.set(item.slot, label);
        }
    }
    return tags;
}

function itemTrimBounds(item) {
    const duration = Number(item?.duration || 0);
    const start = Number(item?.trim_start || 0);
    const end = Number(item?.trim_end || duration);
    const safeStart = Number.isFinite(start) ? Math.max(0, start) : 0;
    const safeEnd = Number.isFinite(end) ? Math.max(safeStart, end) : safeStart;
    return `${safeStart.toFixed(1)}–${safeEnd.toFixed(1)}s`;
}

function imageSlotCard(node, stateWidget, state, slot, ordinal, tag, rerender, displayTitle = null) {
    const isLinked = linked(node, slot);
    const item = state[slot];
    const choose = makeSlotChooser(node, stateWidget, state, slot, "image", rerender);
    const labelText = displayTitle || `参考图 ${ordinal}`;

    if (isLinked) {
        const card = element("div", {
            className: "h3u-img-card linked",
            title: `外部端口 ${externalInputName(slot)} 已覆盖本槽`,
        }, [
            element("span", { className: "h3u-slot-idx", textContent: `⚡ ${tag || labelText}` }),
            element("div", { className: "h3u-empty-inner", style: "color:#fcd34d;" }, [
                svgIcon("plug"),
                element("span", { textContent: `外部 ${externalInputName(slot)}`, style: "color:#fde68a;font-weight:600;" }),
            ]),
        ]);
        return card;
    }

    if (!item) {
        const card = element("div", {
            className: "h3u-img-card",
            ariaLabel: `拖拽或选择${labelText}`,
            title: `拖拽图片到这里或点击选择（${labelText}）`,
            onclick: () => choose(),
        }, [
            element("span", { className: "h3u-slot-idx", textContent: displayTitle || `0${ordinal}` }),
            element("div", { className: "h3u-empty-inner" }, [
                element("div", { className: "h3u-empty-plus", textContent: "+" }),
                element("span", { textContent: labelText }),
            ]),
        ]);
        return bindSlotDrop(card, "image", choose);
    }

    const url = viewUrl(item.path);
    const card = element("div", {
        className: "h3u-img-card filled",
        title: `${item.name}（点击或拖拽可替换）`,
        onclick: () => choose(),
    }, [
        element("span", { className: "h3u-slot-idx", textContent: tag || labelText }),
        element("div", { className: "h3u-card-actions" }, [
            iconButton("replace", "替换图片", () => choose()),
            iconButton("close", "删除图片", () => {
                delete state[slot];
                setState(node, stateWidget, state);
                rerender();
            }, "danger"),
        ]),
        element("img", { src: url, loading: "lazy", decoding: "async", className: "h3u-img-thumb", alt: item.name }),
        element("div", { className: "h3u-img-caption" }, [
            element("span", { textContent: item.name }),
            element("span", { className: "h3u-img-caption-num", textContent: displayTitle ? "" : `#${ordinal}` }),
        ]),
    ]);
    return bindSlotDrop(card, "image", choose);
}

function videoSlotCard(
    node,
    stateWidget,
    state,
    videoSlot,
    pairedSlot,
    ordinal,
    vidTag,
    pairTag,
    activeVideoTrimmer,
    setActiveVideoTrimmer,
    rerender,
) {
    const vid = state[videoSlot];
    const pair = state[pairedSlot];
    const vidLinked = linked(node, videoSlot);
    const pairLinked = linked(node, pairedSlot);
    const isSelVid = activeVideoTrimmer?.kind === "video" && activeVideoTrimmer?.slot === videoSlot;
    const isSelPair = activeVideoTrimmer?.kind === "paired" && activeVideoTrimmer?.slot === pairedSlot;
    const chooseVid = makeSlotChooser(node, stateWidget, state, videoSlot, "video", rerender);
    const choosePair = makeSlotChooser(node, stateWidget, state, pairedSlot, "audio", rerender);

    const card = element("div", {
        className: `h3u-vid-card${vid ? " filled" : ""}${vidLinked ? " linked-vid" : ""}${isSelVid ? " selected" : isSelPair ? " selected-pair" : ""}`,
    });

    let vidMain;
    if (vidLinked) {
        vidMain = element("div", {
            className: "h3u-vid-main",
            title: `外部端口 ${externalInputName(videoSlot)} 已覆盖本槽`,
        }, [
            element("span", { className: "h3u-vid-badge", textContent: `⚡ ${vidTag || `V${ordinal}`}` }),
            element("div", { className: "h3u-empty-inner", style: "color:#fcd34d;" }, [
                svgIcon("plug"),
                element("span", { textContent: `外部 ${externalInputName(videoSlot)}`, style: "color:#fde68a;font-weight:600;" }),
            ]),
        ]);
    } else if (!vid) {
        vidMain = bindSlotDrop(element("div", {
            className: "h3u-vid-main",
            ariaLabel: `拖拽或选择参考视频 ${ordinal}`,
            title: `拖拽视频到这里或点击选择（参考视频 ${ordinal}）`,
            onclick: () => chooseVid(),
        }, [
            element("span", { className: "h3u-vid-badge", textContent: `V${ordinal}` }),
            element("span", { className: "h3u-vid-empty-icon" }, [svgIcon("play")]),
            element("span", { className: "h3u-vid-empty-label", textContent: `参考视频 ${ordinal}` }),
        ]), "video", chooseVid);
    } else {
        const audioAvailability = videoAudioAvailability(vid);
        let audioChip;
        if (audioAvailability === "absent") {
            vid.use_audio = false;
            audioChip = element("span", {
                className: "h3u-orig-audio-none",
                title: "该视频不含音轨，不能启用使用视频原声",
                textContent: "无音轨",
            });
        } else {
            const on = Boolean(vid.use_audio);
            audioChip = element("button", {
                type: "button",
                className: `h3u-orig-audio-chip${on ? " on" : ""}`,
                title: audioAvailability === "unknown" ? "切换是否提取视频原声（运行时确认音轨）" : "切换是否提取视频原声",
                textContent: on ? "🔊 原声开" : "🔇 原声关",
                onclick: (event) => {
                    event.stopPropagation();
                    vid.use_audio = !vid.use_audio;
                    setState(node, stateWidget, state);
                    rerender();
                },
            });
        }

        const toggleVidTrimmer = () => {
            setActiveVideoTrimmer(isSelVid ? null : { kind: "video", slot: videoSlot });
            rerender();
        };
        vidMain = bindSlotDrop(element("div", {
            className: "h3u-vid-main",
            title: `${vid.name}（点击展开裁剪，或拖拽替换）`,
            onclick: toggleVidTrimmer,
        }, [
            element("span", { className: "h3u-vid-badge", textContent: vidTag || `V${ordinal}` }),
            element("div", { className: "h3u-card-actions" }, [
                iconButton("trim", "展开时间轴裁剪", toggleVidTrimmer, isSelVid ? "active" : ""),
                iconButton("replace", "替换视频", () => chooseVid()),
                iconButton("close", "删除视频", () => {
                    delete state[videoSlot];
                    if (isSelVid) setActiveVideoTrimmer(null);
                    setState(node, stateWidget, state);
                    rerender();
                }, "danger"),
            ]),
            element("video", {
                src: viewUrl(vid.path),
                preload: "metadata",
                muted: true,
                className: "h3u-img-thumb",
            }),
            element("div", { className: "h3u-vid-meta-strip" }, [
                element("span", {
                    className: "h3u-range-label",
                    textContent: itemTrimBounds(vid),
                }, []),
                audioChip,
            ]),
        ]), "video", chooseVid);
        vidMain.querySelector(".h3u-range-label").dataset.cardRange = videoSlot;
    }

    const orphanPaired = !(vidLinked || vid?.path) && (pairLinked || pair?.path);
    let pairedDock;
    if (pairLinked) {
        pairedDock = element("div", {
            className: `h3u-paired-dock linked${orphanPaired ? " warn" : ""}`,
            title: orphanPaired
                ? `${externalInputName(pairedSlot)} 必须与同编号 ${externalInputName(videoSlot)} 一起使用；当前缺少对应参考视频。`
                : `外部端口 ${externalInputName(pairedSlot)} 已覆盖本配对音轨`,
        }, [
            element("div", { className: "h3u-paired-dock-label" }, [
                element("span", { className: "h3u-paired-dock-icon", textContent: orphanPaired ? "⚠" : "⚡" }),
                element("span", { textContent: orphanPaired ? `缺视频 · 外部 ${externalInputName(pairedSlot)}` : `${pairTag || "配对"} · 外部 ${externalInputName(pairedSlot)}` }),
            ]),
        ]);
    } else if (!pair) {
        pairedDock = bindSlotDrop(element("div", {
            className: "h3u-paired-dock",
            title: `拖入或点击添加视频 ${ordinal} 的配对音轨`,
            onclick: () => choosePair(),
        }, [
            element("div", { className: "h3u-paired-dock-label" }, [
                element("span", { className: "h3u-paired-dock-icon", textContent: "♫" }),
                element("span", { textContent: `配对音轨 ${ordinal} · 可选` }),
            ]),
            element("span", { className: "h3u-paired-dock-plus", textContent: "+" }),
        ]), "audio", choosePair);
    } else {
        const togglePairTrimmer = () => {
            setActiveVideoTrimmer(isSelPair ? null : { kind: "paired", slot: pairedSlot });
            rerender();
        };
        pairedDock = bindSlotDrop(element("div", {
            className: `h3u-paired-dock filled${orphanPaired ? " warn" : ""}`,
            title: orphanPaired
                ? `${externalInputName(pairedSlot)} 必须与同编号 ${externalInputName(videoSlot)} 一起使用；当前缺少对应参考视频。`
                : `${pair.name}（点击展开波形裁剪，或拖拽替换）`,
            onclick: togglePairTrimmer,
        }, [
            element("div", { className: "h3u-paired-dock-label" }, [
                element("span", { className: "h3u-paired-dock-icon", textContent: orphanPaired ? "⚠" : "♫" }),
                element("span", { textContent: orphanPaired ? `缺视频 · ${pair.name}` : `${pairTag || "配对"} ${pair.name}` }),
            ]),
            element("div", { className: "h3u-mini-actions" }, [
                iconButton("trim", "裁剪配对音轨", togglePairTrimmer, `h3u-icon-btn-sm${isSelPair ? " active-pair" : ""}`),
                iconButton("close", "删除配对音轨", () => {
                    delete state[pairedSlot];
                    if (isSelPair) setActiveVideoTrimmer(null);
                    setState(node, stateWidget, state);
                    rerender();
                }, "h3u-icon-btn-sm danger"),
            ]),
        ]), "audio", choosePair);
    }

    card.append(vidMain, pairedDock);
    return card;
}

function renderMiniWaveBars(seed) {
    const heights = [35, 72, 48, 92, 65, 40, 84, 96, 52, 74, 42, 88, 60, 34, 78, 56, 90, 46];
    return element("div", { className: "h3u-aud-mini-wave" }, heights.map((h, idx) => {
        const pct = ((h + seed * 17 + idx * 11) % 72) + 22;
        return element("i", { style: `height:${pct}%` });
    }));
}

function audioSlotCard(
    node,
    stateWidget,
    state,
    slot,
    ordinal,
    tag,
    activeAudioSlot,
    setActiveAudioSlot,
    quickPreview,
    rerender,
) {
    const isLinked = linked(node, slot);
    const item = state[slot];
    const choose = makeSlotChooser(node, stateWidget, state, slot, "audio", rerender);

    if (isLinked) {
        return element("div", {
            className: "h3u-aud-card linked",
            title: `外部端口 ${externalInputName(slot)} 已覆盖本槽`,
        }, [
            element("div", { className: "h3u-aud-top" }, [
                element("span", { className: "h3u-aud-tag h3u-aud-tag-linked", textContent: `⚡ ${tag || `A${ordinal}`}` }),
            ]),
            element("div", { className: "h3u-aud-foot" }, [
                element("span", { className: "h3u-aud-name", style: "color:#fde68a;", textContent: `外部 ${externalInputName(slot)}` }),
            ]),
        ]);
    }

    if (!item) {
        const card = element("div", {
            className: "h3u-aud-card",
            ariaLabel: `拖拽或选择独立音频 ${ordinal}`,
            title: `拖入音频到这里或点击选择（独立音频 ${ordinal}）`,
            onclick: () => choose(),
        }, [
            element("div", { className: "h3u-aud-empty-top" }, [
                element("span", { style: "color:var(--h3u-aud);font-size:14px;", textContent: "♫" }),
                element("span", { textContent: `独立音频 ${ordinal}` }),
            ]),
            element("div", { className: "h3u-aud-empty-sub", textContent: "拖入或点击" }),
        ]);
        return bindSlotDrop(card, "audio", choose);
    }

    const isSelected = activeAudioSlot === slot;
    const isPlaying = quickPreview.isPlaying(slot);
    const toggleTrimmer = () => {
        setActiveAudioSlot(isSelected ? null : slot);
        rerender();
    };
    const rangeSpan = element("span", { className: "h3u-aud-range", textContent: itemTrimBounds(item) });
    rangeSpan.dataset.cardRange = slot;

    const card = element("div", {
        className: `h3u-aud-card filled${isSelected ? " selected" : ""}`,
        title: `${item.name}（点击展开波形裁剪，或拖拽替换）`,
        onclick: toggleTrimmer,
    }, [
        element("div", { className: "h3u-aud-top" }, [
            element("span", { className: "h3u-aud-tag", textContent: tag || `A${ordinal}` }),
            element("div", { className: "h3u-mini-actions" }, [
                iconButton(isPlaying ? "pause" : "play", isPlaying ? "暂停试听" : "试听选区", () => {
                    quickPreview.toggle(slot, item);
                }, `h3u-icon-btn-md${isPlaying ? " active-aud" : ""}`),
                iconButton("trim", "展开波形裁剪", toggleTrimmer, `h3u-icon-btn-md${isSelected ? " active-aud" : ""}`),
                iconButton("replace", "替换音频", () => choose(), "h3u-icon-btn-md"),
                iconButton("close", "删除音频", () => {
                    if (quickPreview.isPlaying(slot)) quickPreview.stop();
                    delete state[slot];
                    if (isSelected) setActiveAudioSlot(null);
                    setState(node, stateWidget, state);
                    rerender();
                }, "h3u-icon-btn-md danger"),
            ]),
        ]),
        renderMiniWaveBars(ordinal),
        element("div", { className: "h3u-aud-foot" }, [
            element("span", { className: "h3u-aud-name", textContent: item.name }),
            rangeSpan,
        ]),
    ]);
    return bindSlotDrop(card, "audio", choose);
}

function referenceItems(node, state) {
    const items = [];
    const active = (slot) => linked(node, slot) || Boolean(state[slot]?.path);
    const media = (slot) => linked(node, slot) ? null : state[slot];
    const source = (slot) => linked(node, slot) ? `外部 ${externalInputName(slot)}` : state[slot]?.name || "节点内文件";
    IMAGE_SLOTS.filter(active).forEach((slot, index) => items.push({
        tag: `<Picture ${index + 1}>`, kind: "image", slot, media: media(slot), description: `(${source(slot)})`,
    }));
    let audioIndex = 1;
    let videoIndex = 1;
    VIDEO_SLOTS.filter(active).forEach((slot) => {
        const audioSlot = slot.replace("ref_video_", "ref_video_audio_");
        if (active(audioSlot)) items.push({
            tag: `<Audio ${audioIndex++}>`, kind: "audio", slot: audioSlot, media: media(audioSlot), description: `(${source(audioSlot)})`,
        });
        else if (
            !linked(node, slot)
            && state[slot]?.use_audio
            && videoAudioAvailability(state[slot]) !== "absent"
        ) items.push({ tag: `<Audio ${audioIndex++}>`, kind: "audio", slot, media: state[slot], description: "原声" });
        items.push({
            tag: `<Video ${videoIndex++}>`, kind: "video", slot, media: media(slot), description: `(${source(slot)})`,
        });
    });
    AUDIO_SLOTS.filter(active).forEach((slot) => items.push({
        tag: `<Audio ${audioIndex++}>`, kind: "audio", slot, media: media(slot), description: `(${source(slot)})`,
    }));
    return items;
}

function mapping(node, state) {
    const items = referenceItems(node, state);
    return items.map((item) => `${item.tag} ← ${item.slot} ${item.description}`).join("\n") || "暂无节点内参考素材";
}

function promptInput(widget) {
    const candidates = [widget?.inputEl, widget?.element, widget?.domElement, widget?.el];
    for (const candidate of candidates) {
        if (!candidate) continue;
        if (typeof candidate.selectionStart === "number") return candidate;
        const input = candidate.querySelector?.("textarea, input");
        if (input && typeof input.selectionStart === "number") return input;
    }
    return null;
}

function setPromptValue(node, promptWidget, value) {
    promptWidget.value = value;
    promptWidget.callback?.(value);
    node.graph?.setDirtyCanvas?.(true, true);
}

function promptMentionLabel(item) {
    const label = { image: "图片", video: "视频", audio: "音频" }[item.kind];
    const number = item.tag.match(/\d+/)?.[0] || "";
    return `@${label}${number}`;
}

function normalizePromptMentions(value) {
    return String(value || "")
        .replace(/@图片\s*(\d+)/g, "<Picture $1>")
        .replace(/@视频\s*(\d+)/g, "<Video $1>")
        .replace(/@音频\s*(\d+)/g, "<Audio $1>");
}

function promptMentionChip(item) {
    const label = promptMentionLabel(item);
    const icon = { image: "▧", video: "▶", audio: "♫" }[item.kind];
    const chip = element("span", {
        className: `h3u-prompt-mention h3u-prompt-mention-${item.kind}`,
        contentEditable: "false",
        title: `${label} · ${item.media?.name || item.description}`,
        ariaLabel: label,
    });
    chip.dataset.mention = label;
    if (item.kind === "image" && item.media?.path) {
        chip.append(element("img", { src: viewUrl(item.media.path), className: "h3u-prompt-thumb", alt: "" }));
    } else {
        chip.append(element("span", { className: `h3u-prompt-icon h3u-prompt-icon-${item.kind}`, textContent: icon, ariaHidden: "true" }));
    }
    chip.append(element("span", { textContent: label }));
    return chip;
}

function promptEditorValue(editor) {
    return Array.from(editor.childNodes).map((item, index) => {
        if (item.dataset?.mention) return item.dataset.mention;
        if (item.nodeName === "BR") return "\n";
        return `${item.nodeName === "DIV" && index ? "\n" : ""}${item.textContent || ""}`;
    }).join("");
}

function renderPromptEditor(editor, references, value) {
    const parts = String(value || "").split(/(@(?:图片|视频|音频)\d+)/g);
    editor.replaceChildren(...parts.map((part) => {
        const item = references.get(part);
        return item ? promptMentionChip(item) : document.createTextNode(part);
    }));
    if (!editor.childNodes.length || editor.lastChild?.dataset?.mention) editor.append(document.createTextNode(""));
}

function editorRange(editor) {
    const selection = window.getSelection();
    if (selection?.rangeCount && editor.contains(selection.anchorNode)) return selection.getRangeAt(0).cloneRange();
    const range = document.createRange();
    range.selectNodeContents(editor);
    range.collapse(false);
    return range;
}

function setEditorCaret(range) {
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(range);
}

function attachPromptEditor(node, getState, resizeNode) {
    const promptWidget = widget(node, "prompt");
    const input = promptInput(promptWidget);
    if (!promptWidget || !input || PROMPT_EDITORS.has(node)) return false;

    const host = input.parentElement;
    if (!host) return false;
    const minimumHeight = 96;
    const editor = element("div", {
        className: "h3u-prompt-editor",
        contentEditable: "true",
        role: "textbox",
        ariaLabel: "提示词，输入 @ 引用下方已添加的媒体",
        spellcheck: false,
    });
    editor.style.minHeight = `${minimumHeight}px`;
    const savedHeight = Number(node.properties?.[PROMPT_HEIGHT_PROPERTY]);
    if (Number.isFinite(savedHeight)) {
        editor.style.height = `${Math.min(360, Math.max(minimumHeight, savedHeight))}px`;
    }
    host.style.minHeight = `${minimumHeight}px`;
    input.style.display = "none";
    host.append(editor);
    const originalComputeSize = promptWidget.computeSize?.bind(promptWidget);
    const editorHeight = () => Math.max(minimumHeight, Math.ceil(editor.offsetHeight || editor.scrollHeight || 0));
    promptWidget.computeSize = (...args) => {
        const original = originalComputeSize?.(...args) || [0, 0];
        return [original[0], Math.max(original[1] || 0, editorHeight() + 8)];
    };
    const resizeObserver = typeof ResizeObserver === "function" ? new ResizeObserver(() => {
        const height = editorHeight();
        host.style.minHeight = `${height}px`;
        if (node.properties?.[PROMPT_HEIGHT_PROPERTY] !== height) {
            node.properties = { ...(node.properties || {}), [PROMPT_HEIGHT_PROPERTY]: height };
        }
        resizeNode?.();
    }) : null;
    resizeObserver?.observe(editor);

    let menu = null;
    let mentionRange = null;
    const close = () => {
        menu?.remove();
        menu = null;
        mentionRange = null;
    };
    const choose = (item) => {
        const range = mentionRange;
        close();
        if (!range) return;
        range.deleteContents();
        const chip = promptMentionChip(item);
        const spacer = document.createTextNode("");
        range.insertNode(chip);
        chip.after(spacer);
        range.setStart(spacer, 0);
        range.collapse(true);
        editor.focus();
        setEditorCaret(range);
        setPromptValue(node, promptWidget, promptEditorValue(editor));
    };
    const open = () => {
        close();
        mentionRange = editorRange(editor);
        const references = referenceItems(node, getState());
        const choices = references.length ? references.map((item) => {
            const icon = { image: "▧", video: "▶", audio: "♫" }[item.kind];
            const preview = item.kind === "image" && item.media?.path
                ? element("img", { src: viewUrl(item.media.path), className: "h3u-at-preview", alt: "" })
                : element("span", { className: `h3u-at-icon h3u-at-icon-${item.kind}`, textContent: icon });
            return element("button", {
                type: "button",
                className: "h3u-at-choice",
                textContent: "",
                onclick: () => choose(item),
            }, [preview, element("span", { textContent: promptMentionLabel(item) })]);
        }) : [element("span", { className: "h3u-at-empty", textContent: "请先在下方添加图片、视频或音频" })];
        menu = element("div", { className: "h3u-at-menu", role: "menu" }, choices);
        const rangeRect = mentionRange.getBoundingClientRect();
        const rect = rangeRect.width || rangeRect.height ? rangeRect : editor.getBoundingClientRect();
        menu.style.left = `${rect.left}px`;
        menu.style.top = `${rect.bottom + 4}px`;
        document.body.append(menu);
    };
    const onKeyDown = (event) => {
        event.stopPropagation();
        if (event.key === "@") {
            event.preventDefault();
            open();
        } else if (event.key === "Escape") close();
    };
    let referenceKey = null;
    let retokenize = false;
    const onBlur = () => setTimeout(() => {
        close();
        if (retokenize && document.activeElement !== editor) refresh();
    }, 150);
    const sync = () => setPromptValue(node, promptWidget, promptEditorValue(editor));
    const refresh = () => {
        const items = referenceItems(node, getState());
        const key = JSON.stringify(items.map(({ tag, slot, media, description }) => [tag, slot, media?.path, description]));
        const sameText = promptEditorValue(editor) === String(promptWidget.value || "");
        const focused = document.activeElement === editor;
        if (sameText && key === referenceKey && (!retokenize || focused)) return;
        const references = new Map(items.map((item) => [promptMentionLabel(item), item]));
        if (key !== referenceKey) close();
        referenceKey = key;
        if (sameText && focused) {
            // Keep editable text nodes and the current selection intact during an upload.
            for (const chip of editor.querySelectorAll("[data-mention]")) {
                const item = references.get(chip.dataset.mention);
                if (item) {
                    const updated = promptMentionChip(item);
                    chip.title = updated.title;
                    chip.replaceChildren(...updated.childNodes);
                } else {
                    chip.title = "";
                    chip.textContent = chip.dataset.mention;
                }
            }
            retokenize = true;
            return;
        }
        renderPromptEditor(editor, references, promptWidget.value);
        retokenize = false;
    };
    editor.addEventListener("input", sync);
    editor.addEventListener("keydown", onKeyDown);
    editor.addEventListener("blur", onBlur);
    refresh();
    PROMPT_EDITORS.set(node, { refresh, destroy: () => {
        close();
        resizeObserver?.disconnect();
        if (originalComputeSize) promptWidget.computeSize = originalComputeSize;
        else delete promptWidget.computeSize;
        editor.remove();
        input.style.removeProperty("display");
        host.style.removeProperty("min-height");
        PROMPT_EDITORS.delete(node);
    }});
    return true;
}

function visibleSlots(slots, count = slots.length, _node = null, _state = null, _relatedSlots = []) {
    return slots.slice(0, Math.min(slots.length, Math.max(0, Number(count) || 0)));
}

function normalizeState(value) {
    let parsed;
    try { parsed = typeof value === "string" ? JSON.parse(value || "{}") : value; } catch { parsed = {}; }
    if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") parsed = {};
    const state = {};
    for (const [key, item] of Object.entries(parsed)) {
        if (key === "_ui" && item && !Array.isArray(item) && typeof item === "object") {
            state._ui = item;
        } else if (item && !Array.isArray(item) && typeof item === "object" && typeof item.path === "string") {
            state[key] = item;
        }
    }
    return state;
}

function audioReferenceStatus(node, audioTags, promptValue = promptSource(node)) {
    const source = promptValue && typeof promptValue === "object" && "readable" in promptValue
        ? promptValue
        : { connected: false, readable: true, value: String(promptValue || "") };
    const audioVaeConnected = linked(node, "audio_vae");

    if (!source.readable) {
        if (audioVaeConnected) {
            return {
                ok: null,
                message: `audio_vae 已连接，prompt 也已通过外部端口连接。上游文本可能是动态生成，前端无法可靠读取；运行时会按实际 prompt 校验 ${audioTags.join("、")}，此处不再误报缺失。`,
            };
        }
        return {
            ok: false,
            message: `prompt 已通过外部端口连接，但 audio_vae 未连接，参考音频无法编码。`,
        };
    }

    const promptText = normalizePromptMentions(source.value).toLowerCase();
    const missing = audioTags.filter((tag) => !promptText.includes(tag.toLowerCase()));
    if (audioVaeConnected && !missing.length) {
        return {
            ok: true,
            message: `audio_vae 已连接，prompt 已引用：${audioTags.join("、")}。已满足参考音频编码条件。`,
        };
    }
    if (audioVaeConnected) {
        return {
            ok: false,
            message: `audio_vae 已连接，参考音频也已加入槽位；但 prompt 还缺少 ${missing.join("、")}。请在 prompt 中显式使用这些标签。`,
        };
    }
    if (!missing.length) {
        return {
            ok: false,
            message: `prompt 已引用：${audioTags.join("、")}；但 audio_vae 未连接，参考音频无法编码。`,
        };
    }
    return {
        ok: false,
        message: `参考音频已加入槽位；audio_vae 未连接，并且 prompt 还缺少 ${missing.join("、")}。`,
    };
}

function buildDurationPill(durationState, durationWidget) {
    if (durationState.autoEnabled) {
        return statPill("⏱ 按音频自动长度", "dur", "当前已开启按参考音频自动计算生成时长");
    }
    if (!durationWidget) return null;
    const requestedSeconds = Number(durationWidget.value);
    const effectiveFrames = alignedFrameCountFromSeconds(requestedSeconds);
    if (!Number.isFinite(requestedSeconds) || requestedSeconds < MIN_OUTPUT_SECONDS || effectiveFrames == null) {
        return null;
    }
    const actualSeconds = effectiveFrames / H3_FPS;
    const overTrained = effectiveFrames > TRAINED_MAX_FRAMES;
    const tooltip = `手动目标 ${requestedSeconds.toFixed(3)} 秒 → ${effectiveFrames} 帧 → 实际 ${actualSeconds.toFixed(3)} 秒${overTrained ? "（未限制，已超过常见训练范围）" : ""}`;
    return statPill(
        `⏱ ${requestedSeconds.toFixed(1)}s → ${effectiveFrames}帧 (${actualSeconds.toFixed(2)}s)`,
        overTrained ? "warn" : "dur",
        tooltip,
    );
}

function buildPanel(node, stateWidget) {
    let state = {};
    let resizeFrame = 0;
    let renderFrame = 0;
    let audioStatusElement = null;
    let audioStatusTags = [];
    let helpOpen = false;
    let activeVideoTrimmer = null;
    let activeAudioSlot = null;
    let promptSourceUnsubscribe = () => {};

    let previewEl = null;
    let previewSlot = null;
    const stopQuickPreview = (rerenderAfter = false) => {
        if (previewEl) {
            previewEl.pause();
            previewEl.src = "";
            previewEl = null;
        }
        const hadSlot = previewSlot != null;
        previewSlot = null;
        if (rerenderAfter && hadSlot) scheduleRender();
    };
    const quickPreview = {
        isPlaying: (slot) => previewSlot === slot && Boolean(previewEl && !previewEl.paused),
        stop: () => stopQuickPreview(false),
        toggle: (slot, item) => {
            if (previewSlot === slot && previewEl) {
                stopQuickPreview(true);
                return;
            }
            stopQuickPreview(false);
            if (!item?.path || typeof Audio !== "function") return;
            const audio = new Audio(viewUrl(item.path));
            const dur = Number(item.duration || 0);
            const start = Math.max(0, Number(item.trim_start || 0));
            const end = dur > 0 ? Math.min(dur, Math.max(start, Number(item.trim_end || dur))) : Infinity;
            audio.ontimeupdate = () => {
                if (audio.currentTime >= end) stopQuickPreview(true);
            };
            audio.onended = () => stopQuickPreview(true);
            audio.onloadedmetadata = () => {
                if (start > 0 && Number.isFinite(start)) audio.currentTime = start;
            };
            previewEl = audio;
            previewSlot = slot;
            audio.play().catch(() => stopQuickPreview(true));
            scheduleRender();
        },
    };

    const restoreState = () => {
        PENDING_UPLOADS.delete(state);
        state = normalizeState(stateWidget.value);
        PENDING_UPLOADS.set(state, new Set());
        const normalized = JSON.stringify(state);
        if (stateWidget.value !== normalized) stateWidget.value = normalized;
        PROMPT_EDITORS.get(node)?.refresh();
    };
    restoreState();
    const root = element("div", {
        className: "h3u-panel-host",
        tabIndex: 0,
        title: "点击面板后可按 Ctrl+V 粘贴图片、视频或音频",
    });
    const content = element("div", { className: "h3u-panel" });
    root.append(content);
    const panelHeight = () => Math.max(24, Math.ceil(content.scrollHeight || content.getBoundingClientRect().height || 0) + 12);
    const syncPanelWidth = () => {
        const nodeWidth = Math.max(Number(node.size?.[0]) || 0, 560);
        root.style.width = `${Math.max(0, nodeWidth - 20)}px`;
    };
    syncPanelWidth();
    const domWidget = node.addDOMWidget("h3_media_panel", "h3-media", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: panelHeight,
        getMaxHeight: panelHeight,
        getHeight: panelHeight,
        afterResize: syncPanelWidth,
    });
    domWidget.computeSize = (width) => [Math.max(Number(width) || 0, 560), panelHeight()];
    const fitNode = () => {
        cancelAnimationFrame(resizeFrame);
        resizeFrame = requestAnimationFrame(() => {
            hideWidget(stateWidget);
            const width = Math.max(Number(node.size?.[0]) || 0, 560);
            syncPanelWidth();
            // Old workflows can persist a very large node height. Cap the DOM
            // widget and compute from a collapsed height so LiteGraph does not
            // feed that stale height back into the new layout.
            if (node.size) node.size[1] = 1;
            const natural = node.computeSize([width, 1]);
            node.setSize([width, Math.ceil(natural[1])]);
            node.graph?.setDirtyCanvas(true, true);
        });
    };

    const updateAudioStatus = () => {
        if (!audioStatusElement || !audioStatusTags.length) return;
        const status = audioReferenceStatus(node, audioStatusTags, promptSource(node));
        audioStatusElement.className = status.ok === true ? "h3u-audio-ok" : status.ok === false ? "h3u-warning" : "h3u-info";
        audioStatusElement.textContent = status.message;
    };

    const render = () => {
        PROMPT_EDITORS.get(node)?.refresh();
        content.replaceChildren();
        audioStatusElement = null;
        audioStatusTags = [];
        const mode = widget(node, "mode")?.value;
        const durationState = syncDurationControls(node);
        const durationWidget = widget(node, "duration");
        const durationPill = buildDurationPill(durationState, durationWidget);

        if (mode === "text_to_video") {
            content.append(
                element("div", { className: "h3u-topbar" }, [
                    element("div", { className: "h3u-topbar-left" }, [
                        element("span", { className: "h3u-title", textContent: "文生视频" }),
                        element("div", { className: "h3u-stat-pills" }, [durationPill].filter(Boolean)),
                    ]),
                ]),
                element("div", { textContent: "当前模式只使用提示词，节点内媒体不会参与生成。", className: "h3u-empty-state" }),
            );
        } else if (mode === "first_last_frame") {
            content.append(
                element("div", { className: "h3u-topbar" }, [
                    element("div", { className: "h3u-topbar-left" }, [
                        element("span", { className: "h3u-title", textContent: "首尾帧" }),
                        element("div", { className: "h3u-stat-pills" }, [
                            statPill("外部端口优先", "img"),
                            durationPill,
                        ].filter(Boolean)),
                    ]),
                ]),
                element("div", { className: "h3u-section" }, [
                    sectionHeader("画面锚点", "var(--h3u-img)", "首帧与尾帧可独立设置"),
                    element("div", { className: "h3u-frame-grid" }, [
                        imageSlotCard(node, stateWidget, state, "first_frame", 1, "首帧", scheduleRender, "首帧"),
                        imageSlotCard(node, stateWidget, state, "last_frame", 2, "尾帧", scheduleRender, "尾帧"),
                    ]),
                ]),
            );
        } else {
            if (activeVideoTrimmer && !state[activeVideoTrimmer.slot]?.path) activeVideoTrimmer = null;
            if (activeAudioSlot && !state[activeAudioSlot]?.path) activeAudioSlot = null;

            const tags = slotTagMap(node, state);
            const imageCount = IMAGE_SLOTS.filter((slot) => linked(node, slot) || state[slot]?.path).length;
            const videoCount = VIDEO_SLOTS.filter((slot) => linked(node, slot) || state[slot]?.path).length;
            const pairedAudioCount = PAIRED_AUDIO_SLOTS.filter((slot) => linked(node, slot) || state[slot]?.path).length;
            const audioCount = AUDIO_SLOTS.filter((slot) => linked(node, slot) || state[slot]?.path).length;

            content.append(element("div", { className: "h3u-topbar" }, [
                element("div", { className: "h3u-topbar-left" }, [
                    element("span", { className: "h3u-title", textContent: "全模态参考" }),
                    element("div", { className: "h3u-stat-pills" }, [
                        statPill(`图 ${imageCount}/9`, "img"),
                        statPill(`视 ${videoCount}/3`, "vid"),
                        statPill(`音 ${audioCount + pairedAudioCount}/6`, "aud", `配对音轨 ${pairedAudioCount}/3 · 独立音频 ${audioCount}/3`),
                        durationPill,
                    ].filter(Boolean)),
                ]),
                element("div", { className: "h3u-topbar-right" }, [
                    ghostButton(helpOpen ? "▾ 收起映射" : "▸ 标签映射 & 帮助", () => {
                        helpOpen = !helpOpen;
                        scheduleRender();
                    }, helpOpen),
                ]),
            ]));

            const mapText = mapping(node, state);
            if (helpOpen) {
                content.append(element("div", { className: "h3u-help-drawer" }, [
                    element("p", {
                        className: "h3u-help-copy",
                        textContent: "点击面板后按 Ctrl+V，可将剪贴板中的图片、视频或音频加入第一个空槽位；拖拽文件到任意固定槽位可直接放置或替换。",
                    }),
                    element("p", {
                        className: "h3u-help-copy",
                        textContent: "ref_video_audio_0～2 是同编号视频的配对音轨；ref_audio_0～2 是独立参考音频。同槽存在节点内素材和外部接口时，外部接口优先。",
                    }),
                    element("pre", { textContent: mapText, className: "h3u-map-code" }),
                ]));
            }

            audioStatusTags = [...mapText.matchAll(/<Audio \d+>/g)].map((match) => match[0]);
            if (audioStatusTags.length) {
                audioStatusElement = element("div");
                content.append(audioStatusElement);
                updateAudioStatus();
            }

            // Section 1: Fixed 9 Image Slots (3x3)
            const allImages = visibleSlots(IMAGE_SLOTS, IMAGE_SLOTS.length, node, state);
            content.append(element("div", { className: "h3u-section" }, [
                sectionHeader("参考图片", "var(--h3u-img)", `${imageCount}/9 已用 · 常驻 9 槽位，支持拖入/粘贴`),
                element("div", { className: "h3u-img-grid" }, allImages.map((slot, idx) =>
                    imageSlotCard(node, stateWidget, state, slot, idx + 1, tags.get(slot) || null, scheduleRender),
                )),
            ]));

            // Section 2: Fixed 3 Video + Paired Audio Deck (3 columns) + Expandable Studio Trimmer
            const allVideos = visibleSlots(VIDEO_SLOTS, VIDEO_SLOTS.length, node, state, PAIRED_AUDIO_SLOTS);
            const videoSection = element("div", { className: "h3u-section" }, [
                sectionHeader("参考视频 & 配对音轨", "var(--h3u-vid)", `${videoCount}/3 视频 · ${pairedAudioCount}/3 配对音轨 · 点击裁剪展开时间轴`),
                element("div", { className: "h3u-deck-3" }, allVideos.map((videoSlot, idx) => {
                    const pairedSlot = PAIRED_AUDIO_SLOTS[idx];
                    return videoSlotCard(
                        node,
                        stateWidget,
                        state,
                        videoSlot,
                        pairedSlot,
                        idx + 1,
                        tags.get(videoSlot) || null,
                        tags.get(pairedSlot) || null,
                        activeVideoTrimmer,
                        (next) => { activeVideoTrimmer = next; },
                        scheduleRender,
                    );
                })),
            ]);

            if (activeVideoTrimmer && state[activeVideoTrimmer.slot]?.path) {
                const { kind: trimKind, slot: trimSlot } = activeVideoTrimmer;
                const trimItem = state[trimSlot];
                const ordinal = Number(trimSlot.match(/\d+$/)?.[0] || 1);
                const trimUrl = viewUrl(trimItem.path);
                const mediaEl = trimKind === "video"
                    ? element("video", { src: trimUrl, controls: true, preload: "metadata", onclick: (event) => event.stopPropagation() })
                    : element("audio", { src: trimUrl, controls: true, preload: "metadata", className: "h3u-audio", onclick: (event) => event.stopPropagation() });
                const title = trimKind === "video" ? `参考视频 ${ordinal} 轨道裁剪` : `视频 ${ordinal} 配对音轨波形裁剪`;
                const cardRangeEl = videoSection.querySelector(`[data-card-range="${trimSlot}"]`);
                videoSection.append(trimControls(node, stateWidget, state, trimSlot, trimItem, mediaEl, trimKind, trimUrl, {
                    title,
                    onClose: () => {
                        activeVideoTrimmer = null;
                        scheduleRender();
                    },
                    cardRangeEl,
                    rerender: scheduleRender,
                }));
            }
            content.append(videoSection);

            // Section 3: Fixed 3 Independent Audio Deck (3 columns) + Expandable Studio Trimmer
            const allAudios = visibleSlots(AUDIO_SLOTS, AUDIO_SLOTS.length, node, state);
            const audioSection = element("div", { className: "h3u-section" }, [
                sectionHeader("独立参考音频", "var(--h3u-aud)", `${audioCount}/3 已用 · 常驻 3 槽位`),
                element("div", { className: "h3u-deck-3" }, allAudios.map((slot, idx) =>
                    audioSlotCard(
                        node,
                        stateWidget,
                        state,
                        slot,
                        idx + 1,
                        tags.get(slot) || null,
                        activeAudioSlot,
                        (next) => { activeAudioSlot = next; },
                        quickPreview,
                        scheduleRender,
                    ),
                )),
            ]);

            if (activeAudioSlot && state[activeAudioSlot]?.path) {
                const trimItem = state[activeAudioSlot];
                const ordinal = Number(activeAudioSlot.match(/\d+$/)?.[0] || 1);
                const trimUrl = viewUrl(trimItem.path);
                const mediaEl = element("audio", { src: trimUrl, controls: true, preload: "metadata", className: "h3u-audio", onclick: (event) => event.stopPropagation() });
                const cardRangeEl = audioSection.querySelector(`[data-card-range="${activeAudioSlot}"]`);
                audioSection.append(trimControls(node, stateWidget, state, activeAudioSlot, trimItem, mediaEl, "audio", trimUrl, {
                    title: `独立音频 ${ordinal} 波形裁剪`,
                    onClose: () => {
                        activeAudioSlot = null;
                        scheduleRender();
                    },
                    cardRangeEl,
                    rerender: scheduleRender,
                }));
            }
            content.append(audioSection);
        }
        fitNode();
    };
    const scheduleRender = () => {
        cancelAnimationFrame(renderFrame);
        renderFrame = requestAnimationFrame(() => {
            renderFrame = 0;
            render();
        });
    };
    root.addEventListener("paste", async (event) => {
        if (widget(node, "mode")?.value !== "omni_reference") return;
        const files = clipboardMediaFiles(event.clipboardData);
        if (!files.length) return;
        event.preventDefault();
        event.stopPropagation();
        const errors = [];
        const pasteState = state;
        for (const file of files) {
            if (!PENDING_UPLOADS.has(pasteState)) return;
            const kind = fileKind(file);
            const slot = firstOpenMediaSlot(node, pasteState, kind);
            if (!slot) {
                errors.push(`${kind === "image" ? "图片" : kind === "video" ? "视频" : "音频"}槽位已满：${file.name}`);
                continue;
            }
            try {
                await uploadToSlot(node, stateWidget, pasteState, slot, kind, file, scheduleRender);
            } catch (error) {
                errors.push(`${file.name}：${error.message}`);
            }
        }
        if (errors.length && PENDING_UPLOADS.has(pasteState)) alert(errors.join("\n"));
    });
    const bindPromptSource = () => {
        promptSourceUnsubscribe();
        promptSourceUnsubscribe = subscribePromptSource(node, updateAudioStatus);
    };
    const modeWidget = widget(node, "mode");
    if (modeWidget) {
        const original = modeWidget.callback;
        modeWidget.callback = function () {
            const result = original?.apply(this, arguments);
            requestAnimationFrame(() => {
                removeLegacyModelInputs(node);
                expandCollapsedAutogrowInputs(node);
                pruneModeInputs(node);
                ensureNextReferenceInputs(node);
                scheduleOriginalInputLabels(node);
                syncDurationControls(node);
                scheduleRender();
            });
            return result;
        };
    }
    const promptWidget = widget(node, "prompt");
    if (promptWidget) {
        const original = promptWidget.callback;
        promptWidget.callback = function () {
            const result = original?.apply(this, arguments);
            PROMPT_EDITORS.get(node)?.refresh();
            updateAudioStatus();
            return result;
        };
    }
    const autoLengthWidget = widget(node, "auto_length_from_audio");
    if (autoLengthWidget) {
        const original = autoLengthWidget.callback;
        autoLengthWidget.callback = function () {
            const result = original?.apply(this, arguments);
            syncDurationControls(node);
            scheduleRender();
            return result;
        };
    }
    const durationWidget = widget(node, "duration");
    if (durationWidget) {
        const original = durationWidget.callback;
        durationWidget.callback = function () {
            const result = original?.apply(this, arguments);
            scheduleRender();
            return result;
        };
    }
    const originalInputAdded = node.onInputAdded;
    node.onInputAdded = function () {
        const result = originalInputAdded?.apply(this, arguments);
        requestAnimationFrame(() => {
            removeLegacyModelInputs(node);
            expandCollapsedAutogrowInputs(node);
            ensureNextReferenceInputs(node);
            scheduleOriginalInputLabels(node);
        });
        return result;
    };
    const originalConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const result = originalConnectionsChange?.apply(this, arguments);
        scheduleOriginalInputLabels(node);
        requestAnimationFrame(() => {
            ensureNextReferenceInputs(node);
            bindPromptSource();
            scheduleRender();
        });
        return result;
    };
    const originalConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        const savedVersion = Number(info?.properties?.minimax_h3_unified_version || 0);
        migrateDurationInput(info);
        migrateWidgets(info, savedVersion);
        const result = originalConfigure?.apply(this, arguments);
        normalizeOutputs(node);
        node.properties = { ...(node.properties || {}), minimax_h3_unified_version: WORKFLOW_SCHEMA_VERSION };
        removeLegacyModelInputs(node);
        expandCollapsedAutogrowInputs(node);
        pruneModeInputs(node);
        ensureNextReferenceInputs(node);
        scheduleOriginalInputLabels(node);
        restoreState();
        hideWidget(stateWidget);
        bindPromptSource();
        syncDurationControls(node);
        scheduleRender();
        return result;
    };
    const observer = typeof ResizeObserver === "function" ? new ResizeObserver(fitNode) : null;
    observer?.observe(content);
    const originalRemoved = node.onRemoved;
    node.onRemoved = function () {
        PENDING_UPLOADS.delete(state);
        stopQuickPreview(false);
        observer?.disconnect();
        PROMPT_EDITORS.get(node)?.destroy();
        promptSourceUnsubscribe();
        cancelAnimationFrame(resizeFrame);
        cancelAnimationFrame(renderFrame);
        const labelFrame = INPUT_LABEL_RESTORE.get(node);
        if (labelFrame) cancelAnimationFrame(labelFrame);
        INPUT_LABEL_RESTORE.delete(node);
        const stateFrame = STATE_COMMIT_FRAMES.get(node);
        if (stateFrame) cancelAnimationFrame(stateFrame);
        STATE_COMMIT_FRAMES.delete(node);
        return originalRemoved?.apply(this, arguments);
    };
    bindPromptSource();
    syncDurationControls(node);
    requestAnimationFrame(() => attachPromptEditor(node, () => state, fitNode));
    scheduleRender();
}

const STYLE_ID = "minimax-h3-unified-style";
if (!document.getElementById(STYLE_ID)) {
    const stylesheet = document.createElement("link");
    stylesheet.id = STYLE_ID;
    stylesheet.rel = "stylesheet";
    stylesheet.href = new URL("./minimax_h3_unified.css?v=24", import.meta.url).href;
    document.head.append(stylesheet);
}

app.registerExtension({
    name: "MiniMax.H3.Unified",
    async nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        node.properties = { ...(node.properties || {}), minimax_h3_unified_version: WORKFLOW_SCHEMA_VERSION };
        normalizeOutputs(node);
        removeLegacyModelInputs(node);
        scheduleOriginalInputLabels(node);
        requestAnimationFrame(() => {
            removeLegacyModelInputs(node);
            expandCollapsedAutogrowInputs(node);
            pruneModeInputs(node);
            ensureNextReferenceInputs(node);
            scheduleOriginalInputLabels(node);
        });
        const stateWidget = widget(node, "media_state");
        if (!stateWidget) return;
        hideWidget(stateWidget);
        requestAnimationFrame(() => hideWidget(stateWidget));
        buildPanel(node, stateWidget);
    },
});
