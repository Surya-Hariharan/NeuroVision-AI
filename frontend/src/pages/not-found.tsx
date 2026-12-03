import { Link } from "wouter";
import { Layout } from "@/components/layout";

export default function NotFound() {
  return (
    <Layout>
      <div className="mx-auto mt-20 max-w-md px-4">
        <h1 className="text-2xl font-bold">This page does not exist</h1>
        <p className="mt-3"><Link href="/" className="link">Go to scan review</Link></p>
      </div>
    </Layout>
  );
}
