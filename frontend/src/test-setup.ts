import "@testing-library/jest-dom/vitest";

// jsdom lacks object URLs; UploadPanel uses them for thumbnails.
let objectUrlCounter = 0;
if (!URL.createObjectURL) {
  URL.createObjectURL = () => `blob:mock-${objectUrlCounter++}`;
  URL.revokeObjectURL = () => {};
}
