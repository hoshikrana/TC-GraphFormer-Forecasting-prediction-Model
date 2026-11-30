import type { Metadata } from "next";
import Navbar from "@/components/Navbar";
import Footer from "@/components/Footer";
import "./globals.css";

export const metadata: Metadata = {
  title: "TC-GraphFormer | Spatiotemporal Deep Learning for Tropical Cyclone Forecasting",
  description: "Six-head multi-modal spatiotemporal deep learning model forecasting tropical cyclone intensity, rapid intensification, and track displacement from satellite overpasses.",
  keywords: ["tropical cyclone", "weather forecasting", "deep learning", "graph neural networks", "meteorology", "AI for science"],
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans antialiased selection:bg-cyan-500/20 selection:text-cyan-300">
        <Navbar />
        <main className="flex-1 flex flex-col">{children}</main>
        <Footer />
      </body>
    </html>
  );
}

