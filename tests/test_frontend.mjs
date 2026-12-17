import assert from "node:assert/strict";
import fs from "node:fs";

const path = new URL("../web/minimax_h3_unified.js", import.meta.url);
const source = fs.readFileSync(path, "utf8")
    .replace(/^import .*;$/gm, "")
    .split("const STYLE_ID =")[0]
    + `
globalThis.h3Test = {
    migrateDurationInput, migrateWidgets, pruneModeInputs, normalizeOutputs,
    removeLegacyModelInputs, alignedFrameCountFromSeconds, roundHalfToEven,
    canonicalInputName, externalInputName, normalizeState, videoAudioAvailability,
    readJsonResponse, syncDurationControls, expandCollapsedAutogrowInputs, ensureNextReferenceInputs,
    clipboardMediaFiles, firstOpenMediaSlot, visibleSlots, referenceItems, normalizePromptMentions,
    buildPanel, makeSlotChooser, PENDING_UPLOADS, attachPromptEditor, PROMPT_EDITORS, setupWaveformPreview, waveformPeaks,
};`;
eval(source);

const legacyDuration = {
    inputs: [{ name: "length", label: "length", localized_name: "length", widget: { name: "length", label: "length" }, link: 31 }],
};
h3Test.migrateDurationInput(legacyDuration);
assert.equal(legacyDuration.inputs[0].name, "duration");
assert.equal(legacyDuration.inputs[0].link, 31);

const legacyWidgets = { widgets_values: ["omni_reference", "prompt", 1344, 768, 124, "match", "{}"] };
h3Test.migrateWidgets(legacyWidgets, 0);
assert.deepEqual(legacyWidgets.widgets_values, ["omni_reference", "match", "prompt", 1344, 768, 5.167, false, "{}"]);

assert.equal(h3Test.alignedFrameCountFromSeconds(0), 5);
assert.equal(h3Test.alignedFrameCountFromSeconds(5), 124);
assert.equal(h3Test.alignedFrameCountFromSeconds(20), 481);
assert.equal(h3Test.roundHalfToEven(124.5), 124);
assert.equal(h3Test.roundHalfToEven(125.5), 126);
assert.equal(h3Test.videoAudioAvailability({ has_audio: false }), "absent");

const compactSlots = ["slot_1", "slot_2", "slot_3", "slot_4"];
assert.deepEqual(h3Test.visibleSlots(compactSlots, 4, { inputs: [] }, {}), ["slot_1", "slot_2", "slot_3", "slot_4"]);
assert.deepEqual(h3Test.visibleSlots(compactSlots, 2, { inputs: [] }, {
    slot_1: { path: "first.png" },
    slot_4: { path: "fourth.png" },
}), ["slot_1", "slot_2"]);

const tagNode = { inputs: [] };
const taggedMedia = {
    ref_image_1: { path: "portrait.png" },
    ref_video_1: { path: "motion.mp4", use_audio: true },
    ref_audio_1: { path: "voice.wav" },
};
assert.deepEqual(h3Test.referenceItems(tagNode, taggedMedia).map(({ tag, kind, slot }) => [tag, kind, slot]), [
    ["<Picture 1>", "image", "ref_image_1"],
    ["<Audio 1>", "audio", "ref_video_1"],
    ["<Video 1>", "video", "ref_video_1"],
    ["<Audio 2>", "audio", "ref_audio_1"],
]);
assert.equal(h3Test.normalizePromptMentions("让 @图片1 在 @视频 2 中使用 @音频3 说话"), "让 <Picture 1> 在 <Video 2> 中使用 <Audio 3> 说话");

const durationNode = {
    widgets: [
        { name: "mode", value: "omni_reference" },
        { name: "auto_length_from_audio", value: true },
        { name: "duration", value: 5 },
    ],
    graph: { setDirtyCanvas() {} },
};
h3Test.syncDurationControls(durationNode);
assert.equal(durationNode.widgets[2].disabled, true);

function graphNode(inputs, outputs = []) {
    return {
        inputs,
        outputs,
        graph: { _links: new Map(), setDirtyCanvas() {} },
        removeInput(index) {
            const removed = this.inputs[index];
            if (removed?.link != null) this.graph._links.delete(removed.link);
            this.inputs.splice(index, 1);
            for (const link of this.graph._links.values()) {
                if (link.target_slot > index) link.target_slot -= 1;
            }
        },
        removeOutput(index) {
            const removed = this.outputs[index];
            for (const id of removed?.links || []) this.graph._links.delete(id);
            this.outputs.splice(index, 1);
            for (const link of this.graph._links.values()) {
                if (link.origin_slot > index) link.origin_slot -= 1;
            }
        },
        addOutput(name, type) {
            const output = { name, type, links: null };
            this.outputs.push(output);
            return output;
        },
        addInput(name, type, options = {}) {
            const input = { name, type, link: null, ...options };
            this.inputs.push(input);
            return input;
        },
    };
}

const inputNode = graphNode([
    { name: "model", link: 1 },
    { name: "clip", link: null },
    { name: "vae", link: null },
    { name: "audio_vae", link: null },
]);
inputNode.graph._links.set(1, { target_slot: 0 });
assert.equal(h3Test.removeLegacyModelInputs(inputNode), true);
assert.deepEqual(inputNode.inputs.map((item) => item.name), ["clip", "vae", "audio_vae"]);
assert.equal(inputNode.graph._links.has(1), false);

const legacyOutputs = graphNode([], [
    { name: "model", type: "MODEL", links: null },
    { name: "positive", type: "CONDITIONING", links: [11] },
    { name: "av_latent", type: "LATENT", links: [12] },
    { name: "audio", type: "AUDIO", links: [13] },
    { name: "media_info", type: "STRING", links: [14] },
]);
legacyOutputs.graph._links = new Map([
    [11, { origin_slot: 1 }],
    [12, { origin_slot: 2 }],
    [13, { origin_slot: 3 }],
    [14, { origin_slot: 4 }],
]);
assert.equal(h3Test.normalizeOutputs(legacyOutputs), true);
assert.deepEqual(legacyOutputs.outputs.map((item) => [item.name, item.type]), [
    ["positive", "CONDITIONING"],
    ["av_latent", "LATENT"],
    ["audio", "AUDIO"],
]);
assert.equal(legacyOutputs.graph._links.get(11).origin_slot, 0);
assert.equal(legacyOutputs.graph._links.get(12).origin_slot, 1);
assert.equal(legacyOutputs.graph._links.get(13).origin_slot, 2);
assert.equal(legacyOutputs.graph._links.has(14), false);

const modeNode = graphNode([
    { name: "clip", link: null },
    { name: "vae", link: null },
    { name: "audio_vae", link: 21 },
    { name: "first_frame", link: null },
    { name: "last_frame", link: null },
    { name: "ref_image_0", link: null },
]);
modeNode.widgets = [{ name: "mode", value: "text_to_video" }];
modeNode.graph._links.set(21, { target_slot: 2 });
h3Test.pruneModeInputs(modeNode);
assert.deepEqual(modeNode.inputs.map((item) => item.name), ["clip", "vae", "audio_vae"]);
assert.equal(modeNode.inputs[2].link, 21);

assert.deepEqual(h3Test.normalizeState("[1,2]"), {});
assert.equal(h3Test.externalInputName("ref_audio_1"), "ref_audio_0");

const pastedImage = { name: "clipboard.png" };
const pastedAudio = { name: "voice.wav" };
assert.deepEqual(h3Test.clipboardMediaFiles({
    items: [
        { kind: "string", getAsFile: () => null },
        { kind: "file", getAsFile: () => pastedImage },
        { kind: "file", getAsFile: () => pastedAudio },
        { kind: "file", getAsFile: () => ({ name: "notes.txt" }) },
    ],
}), [pastedImage, pastedAudio]);
const pasteNode = graphNode([
    { name: "mode.ref_images.ref_image_0", link: 30 },
]);
assert.equal(h3Test.firstOpenMediaSlot(pasteNode, {}, "image"), "ref_image_2");
assert.equal(h3Test.firstOpenMediaSlot(pasteNode, { ref_audio_1: { path: "voice.wav" } }, "audio"), "ref_audio_2");

const collapsedNode = graphNode([
    { name: "mode.ref_images", type: "*" },
    { name: "mode.ref_videos", type: "*" },
    { name: "mode.ref_video_audios", type: "*" },
    { name: "mode.ref_audios", type: "*" },
    { name: "mode.ref_images.ref_image_1", type: "IMAGE" },
]);
assert.equal(h3Test.expandCollapsedAutogrowInputs(collapsedNode), true);
assert.deepEqual(collapsedNode.inputs.map((item) => [item.name, item.type]), [
    ["mode.ref_images.ref_image_0", "IMAGE"],
    ["mode.ref_videos.ref_video_0", "IMAGE"],
    ["mode.ref_video_audios.ref_video_audio_0", "AUDIO"],
    ["mode.ref_audios.ref_audio_0", "AUDIO"],
    ["mode.ref_images.ref_image_1", "IMAGE"],
]);

const progressiveNode = graphNode([
    { name: "mode.ref_images.ref_image_0", type: "IMAGE", shape: 4, link: null },
    { name: "mode.ref_videos.ref_video_0", type: "IMAGE", link: null },
]);
progressiveNode.widgets = [{ name: "mode", value: "omni_reference" }];
assert.equal(h3Test.ensureNextReferenceInputs(progressiveNode), false);
progressiveNode.inputs[0].link = 41;
assert.equal(h3Test.ensureNextReferenceInputs(progressiveNode), true);
assert.deepEqual(progressiveNode.inputs.map((item) => [item.name, item.type, item.shape]), [
    ["mode.ref_images.ref_image_0", "IMAGE", 4],
    ["mode.ref_videos.ref_video_0", "IMAGE", undefined],
    ["mode.ref_images.ref_image_1", "IMAGE", 4],
]);
assert.equal(h3Test.ensureNextReferenceInputs(progressiveNode), false);
progressiveNode.inputs[2].link = 42;
assert.equal(h3Test.ensureNextReferenceInputs(progressiveNode), true);
assert.equal(progressiveNode.inputs[3].name, "mode.ref_images.ref_image_2");

assert.deepEqual(await h3Test.readJsonResponse({
    ok: true,
    status: 200,
    text: async () => '{"name":"a.wav"}',
}, "上传"), { name: "a.wav" });
await assert.rejects(() => h3Test.readJsonResponse({
    ok: false,
    status: 500,
    text: async () => "500 Internal Server Error",
}, "上传"), /服务端响应异常/);
await assert.rejects(() => h3Test.readJsonResponse({
    ok: true,
    status: 200,
    text: async () => "not-json",
}, "上传"), /服务端响应异常/);

function fakeElement(nodeName) {
    return {
        nodeName, childNodes: [], style: {}, dataset: {},
        append(...children) { this.childNodes.push(...children); },
        replaceChildren(...children) { this.childNodes = children; },
        addEventListener(name, handler) { this[name] = handler; },
        querySelectorAll() { return this.childNodes.filter((child) => child.dataset?.mention); },
    };
}
globalThis.document = { createElement: fakeElement, createTextNode: (textContent) => ({ textContent }) };
globalThis.HTMLElement = class {};
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
globalThis.FormData = class { append() {} };
const alerts = [];
globalThis.alert = (message) => alerts.push(message);
const uploads = [];
const success = (data) => ({ ok: true, status: 200, text: async () => JSON.stringify(data) });
globalThis.api = {
    apiURL: (url) => url,
    fetchApi: (url, options) => url === "/upload/image"
        ? new Promise((resolve) => uploads.push(resolve))
        : success(JSON.parse(options.body)),
};

const panelNode = graphNode([]);
panelNode.widgets = [{ name: "mode", value: "omni_reference" }];
const mediaWidget = { value: "{}" };
let panel;
panelNode.addDOMWidget = (name, type, root) => { panel = root; return {}; };
h3Test.buildPanel(panelNode, mediaWidget);
const paste = (...files) => panel.paste({ clipboardData: { files }, preventDefault() {}, stopPropagation() {} });
const firstPaste = paste({ name: "first.png" });
const secondPaste = paste({ name: "second.png" });
assert.equal(uploads.length, 2);
uploads[1](success({ name: "second.png" }));
await secondPaste;
uploads[0](success({ name: "first.png" }));
await firstPaste;
assert.equal(JSON.parse(mediaWidget.value).ref_image_1.path, "first.png");
assert.equal(JSON.parse(mediaWidget.value).ref_image_2.path, "second.png");

const failedPaste = paste(pastedAudio);
uploads[2]({ ok: false, status: 413 });
await failedPaste;
assert.match(alerts.pop(), /413.*--max-upload-size.*512 MiB/);
const retry = paste(pastedAudio);
uploads[3](success(pastedAudio));
await retry;
assert.equal(JSON.parse(mediaWidget.value).ref_audio_1.path, pastedAudio.name);

const stalePaste = paste(pastedImage, pastedAudio);
mediaWidget.value = "{}";
panelNode.onConfigure({});
uploads[4](success(pastedImage));
await stalePaste;
assert.equal(uploads.length, 5);
assert.equal(mediaWidget.value, "{}");

const manualState = {};
h3Test.PENDING_UPLOADS.set(manualState, new Set());
const choose = h3Test.makeSlotChooser(panelNode, mediaWidget, manualState, "ref_image_1", "image", () => {});
const manual = choose(pastedImage);
assert.equal(h3Test.firstOpenMediaSlot(panelNode, manualState, "image"), "ref_image_2");
await choose(pastedImage);
assert.match(alerts.pop(), /正在上传/);
manualState.ref_image_1 = { path: "replacement.png" };
uploads[5](success(pastedImage));
await manual;
assert.equal(manualState.ref_image_1.path, "replacement.png");
assert.match(alerts.pop(), /已变更/);

const host = fakeElement("div");
const promptWidget = { name: "prompt", value: "使用@图片1", inputEl: { selectionStart: 0, parentElement: host, style: {} } };
const promptNode = { inputs: [{ name: "ref_image_0", link: null }], widgets: [promptWidget] };
h3Test.attachPromptEditor(promptNode, () => taggedMedia);
const editor = host.childNodes[0];
const refresh = h3Test.PROMPT_EDITORS.get(promptNode).refresh;
assert.match(editor.childNodes[1].childNodes[0].src, /portrait.png/);
promptNode.inputs[0].link = 20;
refresh();
assert.equal(h3Test.referenceItems(promptNode, taggedMedia)[0].media, null);
assert.equal(editor.childNodes[1].childNodes[0].nodeName, "span");
promptNode.inputs[0].link = null;
refresh();
assert.match(editor.childNodes[1].childNodes[0].src, /portrait.png/);
document.activeElement = editor;
const textNode = editor.childNodes[0];
textNode.textContent = "改用";
editor.input();
refresh();
assert.equal(editor.childNodes[0], textNode);
taggedMedia.ref_image_1 = { path: "new.png" };
refresh();
assert.equal(editor.childNodes[0], textNode);
assert.match(editor.childNodes[1].childNodes[0].src, /new.png/);

const canvas = { getContext: () => ({ clearRect() {}, fillText() {} }) };
const waveButton = h3Test.setupWaveformPreview(canvas, "local.wav", { duration: 300, size: 64 * 1024 * 1024 });
assert.equal(waveButton.nodeName, "button");
assert.equal(waveButton.textContent, "加载波形");
assert.equal(h3Test.setupWaveformPreview(canvas, "local.wav", { duration: 301 }), undefined);
assert.equal(h3Test.setupWaveformPreview(canvas, "local.wav", { size: 64 * 1024 * 1024 + 1 }), undefined);

let version = 1;
let decodes = 0;
globalThis.fetch = async (url, { headers }) => {
    const etag = `"v${version}"`;
    if (headers["If-None-Match"] === etag) return { status: 304 };
    return {
        ok: true, headers: { get: (key) => key === "ETag" ? etag : null },
        arrayBuffer: async () => new Float32Array([version / 4]).buffer,
    };
};
globalThis.AudioContext = class {
    async decodeAudioData(bytes) {
        decodes++;
        return { getChannelData: () => new Float32Array(bytes) };
    }
    async close() {}
};
assert.equal((await h3Test.waveformPeaks("local.wav", 1))[0], 0.25);
assert.equal((await h3Test.waveformPeaks("local.wav", 1))[0], 0.25);
version++;
assert.equal((await h3Test.waveformPeaks("local.wav", 1))[0], 0.5);
assert.equal(decodes, 2);

const css = fs.readFileSync(new URL("../web/minimax_h3_unified.css", import.meta.url), "utf8");
assert.match(css, /\.h3u-topbar/);
assert.match(css, /\.h3u-img-grid/);
assert.match(css, /\.h3u-deck-3/);
assert.match(css, /\.h3u-trim-window/);
assert.match(css, /\.h3u-trim-handle-left/);
assert.match(css, /\.h3u-trim-handle-right/);
assert.match(css, /\.h3u-at-choice/);
assert.match(css, /\.h3u-at-preview/);
assert.match(css, /resize:vertical/);
assert.match(css, /repeat\(auto-fit,minmax\(180px,1fr\)\)/);

console.log("frontend tests passed");
