"use strict";
const $ = id => document.getElementById(id);
const pad = $("pad");
const pen = pad.getContext("2d");
let active = null, sample = null, revision = 0;
$("accuracy").textContent = (100 * digitModel.accuracy).toFixed(2) + "%";

function show(scores) {
  const best = scores ? scores.indexOf(Math.max(...scores)) : -1;
  $("digit").textContent = scores ? best : "?";
  $("score").textContent = scores ? (scores[best]*100).toFixed(2) + "% confidence" : "Ready to classify";
  $("detail").textContent = scores ? "Most likely digit: " + best : "Add a digit to see its scores.";
  $("bars").replaceChildren();
  for (let i = 0; i < 10; i++) {
    const row = document.createElement("div");
    row.className = i === best ? "bar winner" : "bar";
    const percent = scores ? scores[i] * 100 : 0;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("i");
    fill.style.width = percent + "%";
    track.append(fill);
    const label = document.createElement("span");
    label.textContent = scores ? percent.toFixed(1) + "%" : "—";
    row.append(String(i), track, label);
    $("bars").append(row);
  }
}

function reset() {
  revision++;
  active = sample = null;
  pen.clearRect(0,0,420,420);
  $("hint").hidden = false;
  $("error").textContent = "";
  show(null);
}

function predict() {
  try {
    show(classify(sample || prepare(pad)));
    $("error").textContent = "";
    if (innerWidth <= 740) $("digit").scrollIntoView({block:"center"});
  } catch (error) {
    show(null);
    $("error").textContent = error.message;
  }
}

function draw(event, start) {
  const rect = pad.getBoundingClientRect();
  const x = (event.clientX - rect.left) * pad.width / rect.width;
  const y = (event.clientY - rect.top) * pad.height / rect.height;
  pen.strokeStyle = "white";
  pen.lineWidth = 30;
  pen.lineCap = pen.lineJoin = "round";
  if (start) { pen.beginPath(); pen.moveTo(x, y); }
  pen.lineTo(x, y);
  pen.stroke();
}

pad.onpointerdown = event => {
  if (active !== null) return;
  if (sample) reset();
  revision++;
  active = event.pointerId;
  pad.setPointerCapture(active);
  $("hint").hidden = true;
  $("error").textContent = "";
  show(null);
  draw(event, true);
};
pad.onpointermove = event => {
  if (active === event.pointerId) draw(event, false);
};
pad.onlostpointercapture = () => { active = null; };
$("clear").onclick = reset;
$("predict").onclick = predict;
$("upload").onclick = () => $("file").click();
$("file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  reset();
  const ticket = revision;
  try {
    if (!["image/png","image/jpeg","image/webp"].includes(file.type) || file.size > 5242880)
      throw Error();
    const img = await createImageBitmap(file);
    if (ticket !== revision) { img.close(); return; }
    const scale = 420 / Math.max(img.width, img.height);
    const w = img.width * scale, h = img.height * scale;
    // Match the image background when padding a non-square upload.
    pen.fillStyle = "white";
    pen.fillRect(0,0,420,420);
    pen.drawImage(img,0,0,420,420);
    const rgba = pen.getImageData(0,0,420,420).data;
    let sum = 0;
    for (let i=0; i<rgba.length; i+=4) sum += rgba[i]+rgba[i+1]+rgba[i+2];
    pen.fillStyle = sum > 420*420*3*127 ? "white" : "black";
    pen.fillRect(0,0,420,420);
    pen.drawImage(img, (420-w)/2, (420-h)/2, w, h);
    img.close();
    $("hint").hidden = true;
    predict();
  } catch {
    if (ticket === revision) $("error").textContent = "Choose a valid PNG, JPEG or WebP up to 5 MB.";
  }
};

digitModel.examples.forEach((pixels, index) => {
  const button = document.createElement("button");
  button.setAttribute("aria-label", "Try sample " + index);
  const thumb = document.createElement("canvas");
  thumb.width = thumb.height = 28;
  const ctx = thumb.getContext("2d");
  const image = ctx.createImageData(28,28);
  pixels.forEach((value,i) => image.data.set([255,255,255,value], i*4));
  ctx.putImageData(image,0,0);
  button.append(thumb);
  $("choices").append(button);
  button.onclick = () => {
    reset();
    sample = pixels;
    $("hint").hidden = true;
    pen.drawImage(thumb,0,0,420,420);
    predict();
  };
});
reset();
