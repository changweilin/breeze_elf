import assert from "node:assert/strict";
import test from "node:test";
import {
  VOICE_SAMPLE_RATE,
  base64ToBytes,
  filesToZipBlob,
  int16ToWavBlob,
  pcm16BytesToWavBlob,
} from "../web/audio-utils.js";

test("VOICE_SAMPLE_RATE is 16000 Hz", () => {
  assert.equal(VOICE_SAMPLE_RATE, 16000);
});

test("base64ToBytes decodes standard payloads", () => {
  const bytes = base64ToBytes(Buffer.from("breeze-elf").toString("base64"));
  assert.equal(Buffer.from(bytes).toString("utf8"), "breeze-elf");
});

test("int16ToWavBlob writes valid 44-byte RIFF/WAVE PCM16 header", async () => {
  const samples = new Int16Array([0, 1000, -1000, 32767]);
  const blob = int16ToWavBlob(samples, 16000);
  const buf = Buffer.from(await blob.arrayBuffer());
  assert.equal(buf.toString("ascii", 0, 4), "RIFF");
  assert.equal(buf.toString("ascii", 8, 12), "WAVE");
  assert.equal(buf.readUInt32LE(24), 16000);
  assert.equal(buf.readUInt16LE(34), 16);
  assert.equal(buf.length, 44 + samples.byteLength);
});

test("pcm16BytesToWavBlob wraps raw PCM chunks", async () => {
  const chunk = new Uint8Array([0, 0, 1, 0]);
  const blob = pcm16BytesToWavBlob([chunk], 16000);
  const buf = Buffer.from(await blob.arrayBuffer());
  assert.equal(buf.toString("ascii", 0, 4), "RIFF");
  assert.equal(buf.length, 44 + 4);
});

test("filesToZipBlob produces valid PK zip archive", async () => {
  const blob = filesToZipBlob([
    { name: "hello.txt", bytes: new TextEncoder().encode("hi") },
  ]);
  const buf = Buffer.from(await blob.arrayBuffer());
  assert.equal(buf.toString("ascii", 0, 2), "PK");
  assert.ok(buf.includes(Buffer.from("hello.txt")));
});
