import "@google/model-viewer";

interface Props {
  modelUrl: string;
}

export function ProductPageMock({ modelUrl }: Props) {
  return (
    <div className="storefront">
      <header className="store-header">
        <span className="store-logo">AURELIA</span>
        <nav>Rings · Necklaces · Earrings · Watches</nav>
      </header>
      <main className="product-page">
        <div className="product-media">
          <model-viewer
            src={modelUrl}
            alt="Product in 3D"
            camera-controls
            auto-rotate
            ar
            shadow-intensity="1"
            style={{ width: "100%", height: "480px" }}
          />
          <p className="media-hint">Drag to rotate · scroll to zoom · tap the AR icon on your phone</p>
        </div>
        <div className="product-info">
          <h1>Aurora Ring</h1>
          <p className="price">$1,290</p>
          <p className="desc">
            18k gold band with a brilliant-cut stone. Explore every angle in 3D — or view it in
            your own space with AR.
          </p>
          <button className="add-to-cart">Add to cart</button>
          <p className="fine-print">Free shipping · 30-day returns</p>
        </div>
      </main>
    </div>
  );
}
