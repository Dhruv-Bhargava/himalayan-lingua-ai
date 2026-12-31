import type { Metadata } from "next";
import "./style.css";

export const metadata: Metadata = {
  title: "Community Contributions · Himalayan Lingua AI",
  description: "Collect and review Lepcha and Bhutia language material.",
};

export default function Layout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
