const input = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const result = document.getElementById("result");

input.addEventListener("change", () => {
  const file = input.files[0];
  preview.src = URL.createObjectURL(file);
  preview.style.display = "block";
});

function uploadImage() {
  const file = input.files[0];
  if (!file) return alert("Please select an image");

  const formData = new FormData();
  formData.append("file", file);

  result.innerHTML = "Generating caption...";

  fetch("http://127.0.0.1:8000/predict", {
    method: "POST",
    body: formData,
  })
    .then((res) => res.json())
    .then((data) => {
      result.innerHTML = `<strong>Caption:</strong> ${data.caption}`;
    })
    .catch(() => {
      result.innerHTML = "Error generating caption.";
    });
}
