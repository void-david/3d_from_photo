import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { PhotoTips } from "./PhotoTips";

it("renders the photo tips under an open collapsible panel", () => {
  render(<PhotoTips />);
  expect(screen.getByText(/get the best 3d result/i)).toBeInTheDocument();
  expect(screen.getByText(/¾ angle/i)).toBeInTheDocument();
  expect(screen.getByText(/fill the frame/i)).toBeInTheDocument();
  expect(screen.getByText(/matte products/i)).toBeInTheDocument();
  expect(screen.getByText(/even lighting/i)).toBeInTheDocument();
  const details = document.querySelector("details.photo-tips");
  expect(details).not.toBeNull();
  expect(details!.hasAttribute("open")).toBe(true);
});
