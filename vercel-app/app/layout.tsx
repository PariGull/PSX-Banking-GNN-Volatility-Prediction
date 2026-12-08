import type { Metadata } from "next"; import "./globals.css";
export const metadata: Metadata = { title:"PSX Banking | GNN Intelligence", description:"Graph neural network based volatility prediction and risk analytics for Pakistan Stock Exchange banking companies." };
export default function RootLayout({children}:{children:React.ReactNode}) { return <html lang="en"><body>{children}</body></html>; }
