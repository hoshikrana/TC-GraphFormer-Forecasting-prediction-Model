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
      <body className="min-h-screen bg-[#0D141C] text-[#E7EDF3] flex flex-col font-sans antialiased selection:bg-[#4CA6A2]/25 selection:text-[#E7EDF3]">
        <Navbar />
        <main className="flex-1 flex flex-col">{children}</main>
        <Footer />
      </body>
    </html>
  );
}

