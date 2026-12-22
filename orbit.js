// Only load the additional angles when the visitor asks for one.
const views = [
  ['8.5', 'A black hole seen just above its disk, with bands of blue and violet light curving around the shadow.'],
  ['26', 'An oblique view of the black hole showing more of the spiraling disk.'],
  ['60', 'A view from high above the black hole, looking into a bright ring of swirling gas.'],
];

const disk = document.querySelector('#disk');
const rotate = document.querySelector('#rotate');
const statusText = document.querySelector('#view-status');
let current = 0;
rotate.hidden = false;

rotate.addEventListener('click', async () => {
  if (rotate.getAttribute('aria-busy') === 'true') return;
  const next = (current + 1) % views.length;
  const [angle, description] = views[next];
  const image = new Image();
  image.src = 'assets/view-' + angle + '.webp';
  rotate.setAttribute('aria-busy', 'true');
  try {
    await image.decode();
    disk.src = image.src;
    disk.alt = description;
    current = next;
    statusText.textContent = description;
  } catch {
    statusText.textContent = 'Could not load the next view. Try again.';
  } finally {
    rotate.removeAttribute('aria-busy');
  }
});
