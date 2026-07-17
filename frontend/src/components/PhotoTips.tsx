const TIPS = [
  {
    title: "Shoot at a ¾ angle",
    detail:
      "A slightly raised, diagonal view gives the model depth cues — straight-on catalog shots flatten the result.",
  },
  {
    title: "Fill the frame",
    detail: "Get close, and keep the product on a plain, contrasting background.",
  },
  {
    title: "Chunky, matte products work best",
    detail:
      "Shoes, bags, watches, and ceramics reconstruct well. Thin or mirror-shiny items (rings, fine jewelry) are the hardest for any single-photo model.",
  },
  {
    title: "Use even lighting",
    detail: "Soft, uniform light without harsh shadows keeps the geometry clean.",
  },
];

export function PhotoTips() {
  return (
    <details className="photo-tips" open>
      <summary>Get the best 3D result</summary>
      <ul>
        {TIPS.map((tip) => (
          <li key={tip.title}>
            <strong>{tip.title}.</strong> {tip.detail}
          </li>
        ))}
      </ul>
    </details>
  );
}
