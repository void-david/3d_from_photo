import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// jsdom lacks object URLs; UploadPanel uses them for thumbnails.
let objectUrlCounter = 0;
if (!URL.createObjectURL) {
  URL.createObjectURL = () => `blob:mock-${objectUrlCounter++}`;
  URL.revokeObjectURL = () => {};
}

// Clean up DOM after each test
afterEach(() => {
  cleanup();
});
