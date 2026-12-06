const scenes = [
  {
    title: "Outdoor walk",
    image: "hero-gait.webp",
    alt: "Five amber meshes show successive poses from a single outdoor walk.",
    caption: "Five poses sampled one second apart on EMDB-2 sequence P7/55."
  },
  {
    title: "Outdoor walk in the scene",
    image: "hero-walk.webp",
    alt: "Three groups of gray, blue and orange bodies are plotted along a point-cloud path.",
    caption: "P7/55 at frames 1430, 1480 and 1530. Gray is ground truth, blue is OnlineHMR and orange is FootAnchor."
  },
  {
    title: "Figure skating",
    image: "hero-skating.webp",
    alt: "Orange poses trace an arc across a reconstructed indoor ice rink.",
    caption: "Orange meshes trace the skater’s path. Depth Anything 3 supplies the cameras and rink geometry."
  },
  {
    title: "Road running",
    image: "hero-running.webp",
    alt: "Orange body meshes follow a runner along a reconstructed road.",
    caption: "The runner’s poses are sampled every two frames in a scene reconstructed with Depth Anything 3."
  }
];
const sceneImage = document.getElementById("scene-image");
const sceneTitle = document.getElementById("scene-title");
const sceneCaption = document.getElementById("scene-caption");
let sceneIndex = 0;

function changeScene(step) {
  sceneIndex = (sceneIndex + step + scenes.length) % scenes.length;
  const scene = scenes[sceneIndex];
  sceneImage.src = "assets/" + scene.image;
  sceneImage.alt = scene.alt;
  sceneTitle.textContent = scene.title;
  sceneCaption.textContent = scene.caption;
}

document.getElementById("prev-scene").addEventListener("click", () => changeScene(-1));
document.getElementById("next-scene").addEventListener("click", () => changeScene(1));
